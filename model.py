import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch.utils.data import Dataset
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

ATTN_DROPOUT_RATE = 0.5
num_views = 3


class FullFeatureSceneDataset(Dataset):
    def __init__(self, feature_tensors, labels_tensor):
        super().__init__()
        self.feature_tensors = feature_tensors
        self.labels = labels_tensor.tolist()
        self.length = labels_tensor.size(0)
        self.num_views = len(feature_tensors)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        views = []
        for v in range(self.num_views):
            feat = self.feature_tensors[v][idx]
            norm = torch.linalg.norm(feat)
            if norm > 1e-12:
                feat = feat / norm
            views.append(feat)
        label = self.labels[idx]
        return views, label


def features_collate_fn(batch):
    first_views, _ = batch[0]
    actual_num_views = len(first_views)
    view_lists = [[] for _ in range(actual_num_views)]
    labels = []
    for views, label in batch:
        if len(views) != actual_num_views:
            raise ValueError(f"Expected {actual_num_views} views per sample, got {len(views)}")
        for i in range(actual_num_views):
            view_lists[i].append(views[i])
        labels.append(label)
    view_tensors = [torch.stack(view_lists[i], axis=0).float() for i in range(actual_num_views)]
    labels_t = torch.tensor(labels, dtype=torch.long)
    return view_tensors, labels_t


class MutualInfoBranch(nn.Module):
    def __init__(self, in_dim, out_dim, large_kernel, enhanced=False):
        super().__init__()
        if enhanced:
            self.pair_mlp = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim // 2),
                nn.GELU(),
                nn.Linear(out_dim // 2, out_dim)
            )
        else:
            self.pair_mlp = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))

        conv_in_ch = in_dim
        self.conv = nn.Conv1d(in_channels=conv_in_ch, out_channels=out_dim, kernel_size=large_kernel,
                              padding=large_kernel // 2)
        self.attn = nn.Linear(out_dim, 1)

    def forward(self, pair_features, aggregate=True):
        if pair_features.dim() == 4:
            B, V_stacked, L, D = pair_features.shape
            pair_features = pair_features.permute(0, 1, 3, 2).reshape(B * V_stacked, D, L)

        if pair_features.dim() == 1:
            pair_features = pair_features.unsqueeze(0)

        if not aggregate:
            return self.pair_mlp(pair_features)
        if pair_features.dim() == 3:
            x = pair_features
        elif pair_features.dim() == 2:
            x = pair_features.transpose(0, 1).unsqueeze(0)
        else:
            raise ValueError(f"MiBranch input has unexpected final shape: {pair_features.shape}")

        x = self.conv(x)
        x = F.relu(x)
        if x.dim() == 3:
            x = x.squeeze(0).transpose(0, 1)
        else:
            x = x.transpose(0, 1)

        attn_scores = self.attn(x)
        weights = F.softmax(attn_scores, dim=0)
        fused = torch.sum(x * weights, dim=0)
        return fused


class MultiHeadAttention(nn.Module):
    def __init__(self, feature_dim, num_heads):
        super().__init__()
        assert feature_dim % num_heads == 0
        self.feature_dim = feature_dim
        self.num_heads = num_heads

        self.d_k = feature_dim // num_heads
        self.q_linear = nn.Linear(feature_dim, feature_dim)
        self.k1_linear = nn.Linear(feature_dim, feature_dim)
        self.v1_linear = nn.Linear(feature_dim, feature_dim)
        self.k2_linear = nn.Linear(feature_dim, feature_dim)
        self.v2_linear = nn.Linear(feature_dim, feature_dim)

    def forward(self, H, Z, Z_prime):
        num_views_local, num_samples, feat = H.size()
        nh = self.num_heads
        d_k = self.d_k

        Q_all = self.q_linear(H).view(num_views_local, num_samples, nh, d_k)

        K1 = self.k1_linear(Z).view(num_samples, nh, d_k)
        V1 = self.v1_linear(Z).view(num_samples, nh, d_k)

        if Z_prime.dim() != 2:
            raise ValueError(f"Z_prime must be (V, D), got dimension {Z_prime.dim()}")
        if Z_prime.size(0) != num_views_local:
            raise ValueError(f"Z_prime num_views ({Z_prime.size(0)}) does not match H num_views ({num_views_local})")
        K2_v = self.k2_linear(Z_prime).view(num_views_local, nh, d_k)
        V2_v = self.v2_linear(Z_prime).view(num_views_local, nh, d_k)

        K1_h, V1_h = K1.permute(1, 0, 2), V1.permute(1, 0, 2)

        outputs_per_view = []
        sqrt_dk = d_k ** 0.5

        for v in range(num_views_local):
            Q_v = Q_all[v].permute(1, 0, 2)
            scores1 = torch.matmul(Q_v, K1_h.transpose(-2, -1)) / sqrt_dk
            out1 = torch.matmul(F.softmax(scores1, dim=-1), V1_h)
            K2_v_h = K2_v[v].unsqueeze(1).permute(0, 1, 2)
            V2_v_h = V2_v[v].unsqueeze(1).permute(0, 1, 2)
            scores2 = torch.matmul(Q_v, K2_v_h.transpose(-2, -1)) / sqrt_dk
            out2 = torch.matmul(F.softmax(scores2, dim=-1), V2_v_h)
            out_h = (out1 + out2).permute(1, 0, 2).contiguous().view(num_samples, -1)
            outputs_per_view.append(out_h)

        return torch.stack(outputs_per_view, dim=0)


class AttentionContrastiveModule(nn.Module):
    def __init__(self, feature_dim, hidden_dim, num_heads, attn_dropout_rate):
        super().__init__()
        self.mha = MultiHeadAttention(feature_dim, num_heads)
        self.ln = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(attn_dropout_rate)
        self.cnn = nn.Sequential(
            nn.Conv1d(feature_dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, 1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, feature_dim, 1)
        )

    def forward(self, H, Z, Z_prime):
        H_fused = self.mha(H, Z, Z_prime)
        H_fused = self.ln(H_fused)
        H_fused = self.dropout(H_fused)
        x = H_fused.permute(0, 2, 1)
        out = self.cnn(x).permute(0, 2, 1)
        H_hat = out + H
        return H_hat


class FuzzyCredibilityEstimator(nn.Module):
    def __init__(self, feature_dim, num_classes, p_norm=2):
        super().__init__()
        self.num_classes = num_classes
        self.p_norm = p_norm
        self.membership_head = nn.Linear(feature_dim, num_classes)

    def forward(self, H_v):
        a = torch.sigmoid(self.membership_head(H_v))
        a_norm = torch.norm(a, p=self.p_norm, dim=1, keepdim=True).clamp(min=1e-8)
        m = F.relu(a / a_norm)

        K = self.num_classes
        m_expanded = m.unsqueeze(1).expand(-1, K, -1)
        mask = torch.eye(K, device=m.device).bool().unsqueeze(0)
        m_masked = m_expanded.masked_fill(mask, float('-inf'))
        max_other, _ = m_masked.max(dim=2)
        e = 1.0 - max_other
        c = 0.5 * (m + e)
        C, _ = c.max(dim=1)
        return C, c, m


class StudentAdapter(nn.Module):
    def __init__(self, feature_dim, num_heads=4):
        super().__init__()
        assert feature_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(feature_dim, feature_dim)
        self.k = nn.Linear(feature_dim, feature_dim)
        self.v = nn.Linear(feature_dim, feature_dim)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        self.attn_dropout = nn.Dropout(0.2)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(feature_dim, feature_dim)
        )
        self.ln = nn.LayerNorm(feature_dim)
        self.out_dropout = nn.Dropout(0.2)

    def forward(self, H_v):
        # H_v: (V, N, D)
        V_num, N, D = H_v.shape
        H_perm = H_v.permute(1, 0, 2)  # (N, V, D)

        nh, hd = self.num_heads, self.head_dim
        Q = self.q(H_perm).view(N, V_num, nh, hd).transpose(1, 2)  # (N, h, V, d)
        K = self.k(H_perm).view(N, V_num, nh, hd).transpose(1, 2)
        V = self.v(H_perm).view(N, V_num, nh, hd).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (N, h, V, V)
        attn = self.attn_dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn, V)                              # (N, h, V, d)
        context = context.transpose(1, 2).contiguous().view(N, V_num, D)  # (N, V, D)
        context = self.out_proj(context).permute(1, 0, 2)           # (V, N, D)

        delta = self.mlp(context)
        return self.ln(H_v + self.out_dropout(delta))


class DynamicFusionWeights(nn.Module):
    def __init__(self, feature_dim, alpha=1.0):
        super().__init__()
        self.score_proj = nn.Linear(feature_dim, 1)
        self.alpha = alpha

    def forward(self, Hstudent_stack, C_stack):
        V, N, D = Hstudent_stack.shape
        scores = self.score_proj(Hstudent_stack).squeeze(-1)
        scores = scores + self.alpha * C_stack
        omega = F.softmax(scores, dim=0)
        f = torch.sum(omega.unsqueeze(-1) * Hstudent_stack, dim=0)
        return f, omega


class CredibilityAwareDistillationLoss(nn.Module):
    def __init__(self, beta=0.5):
        super().__init__()
        self.beta = beta

    def forward(self, Hstudent_stack, Hfused_stack, C_stack=None):
        Hfused_sg = Hfused_stack.detach()

        Hstudent_norm = F.normalize(Hstudent_stack, p=2, dim=-1)
        Hfused_norm = F.normalize(Hfused_sg, p=2, dim=-1)

        mse = torch.sum((Hstudent_norm - Hfused_norm) ** 2, dim=-1)

        cos_sim = F.cosine_similarity(Hstudent_norm, Hfused_norm, dim=-1)
        cos_loss = 1.0 - cos_sim

        combined = self.beta * mse + (1.0 - self.beta) * cos_loss
        loss = combined.mean()

        return loss


class TeacherStudentMultiViewClassifier(nn.Module):
    def __init__(self, num_views, input_dims_per_view, num_samples, num_classes, feature_dim, hidden_dim, kernel_size,
                 num_heads, attn_dropout_rate, distill_beta=0.5, fusion_alpha=1.0, lambda_cred=0.5,
                 enc_dropout=0.4):
        super().__init__()
        self.num_views = num_views
        self.feature_dim = feature_dim
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.lambda_cred = lambda_cred

        encoders = []
        for in_dim in input_dims_per_view:
            enc = nn.Sequential(
                nn.Linear(in_dim, feature_dim // 2),
                nn.BatchNorm1d(feature_dim // 2),
                nn.GELU(),
                nn.Dropout(enc_dropout),
                nn.Linear(feature_dim // 2, feature_dim),
                nn.GELU(),
                nn.Dropout(enc_dropout),
            )
            encoders.append(enc)
        self.encoders = nn.ModuleList(encoders)

        self.fce = FuzzyCredibilityEstimator(feature_dim, num_classes)
        self.mi_modules = nn.ModuleList([
            MutualInfoBranch(feature_dim * 2, feature_dim, kernel_size, enhanced=True),
            MutualInfoBranch(feature_dim * 2, feature_dim, kernel_size, enhanced=False),
            nn.Linear(feature_dim, feature_dim)
        ])
        self.sample_mi_branch = self.mi_modules[0]
        self.view_mi_branch = self.mi_modules[1]
        self.attention_contrastive_module = AttentionContrastiveModule(feature_dim, hidden_dim, num_heads,
                                                                       attn_dropout_rate)
        self.teacher_classifier = nn.Linear(feature_dim, num_classes)
        self.student_adapter = StudentAdapter(feature_dim)
        self.dynamic_fusion = DynamicFusionWeights(feature_dim, alpha=fusion_alpha)
        self.classifier_modules = nn.ModuleList([
            nn.Linear(feature_dim, feature_dim),
            nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.GELU(),
                nn.utils.weight_norm(nn.Linear(hidden_dim // 2, num_classes))
            )
        ])
        self.fusion_transform = self.classifier_modules[0]
        self.classifier = self.classifier_modules[1]
        self.distill_loss_fn = CredibilityAwareDistillationLoss(beta=distill_beta)

    def _compute_sample_level_prior(self, H, C_all, device):
        V, N, D = H.shape
        # 样本级 K 公式：从 V 个视图中选可信度最高的前 1/2
        K_sample = max(1, math.ceil(V / 2))
        Z_list = []
        for i in range(N):
            sample_features = H[:, i, :]   # (V, D)
            sample_cred = C_all[:, i]       # (V,)

            actual_K = min(K_sample, V)
            if actual_K < 2:
                Z_list.append(sample_features.mean(dim=0))
                continue

            # Step 1：按可信度筛选 top-K 个视图
            _, top_indices = torch.topk(sample_cred, actual_K)
            pool_features = sample_features[top_indices]   # (actual_K, D)

            # Step 2：对筛选出的视图计算余弦相似度矩阵
            norm_feats = F.normalize(pool_features, dim=1)
            sim_matrix = torch.matmul(norm_feats, norm_feats.t())  # (actual_K, actual_K)
            diag_mask = torch.eye(actual_K, device=device).bool()
            sim_matrix.masked_fill_(diag_mask, float('-inf'))

            # Step 3：贪心配对——每次找相似度最高的两个，拼接后屏蔽
            paired_features = []
            active_mask = torch.ones(actual_K, dtype=torch.bool, device=device)

            while active_mask.sum() >= 2:
                if sim_matrix.max() == float('-inf'):
                    break
                flat_idx = torch.argmax(sim_matrix).item()
                idx1 = flat_idx // actual_K
                idx2 = flat_idx % actual_K

                paired_features.append(torch.cat([pool_features[idx1], pool_features[idx2]], dim=0))

                active_mask[idx1] = False
                active_mask[idx2] = False
                sim_matrix[idx1, :] = float('-inf')
                sim_matrix[:, idx1] = float('-inf')
                sim_matrix[idx2, :] = float('-inf')
                sim_matrix[:, idx2] = float('-inf')

            if len(paired_features) > 0:
                pair_stack = torch.stack(paired_features, dim=0)
                z_i = self.sample_mi_branch(pair_stack)
                Z_list.append(z_i)
            else:
                Z_list.append(sample_features.mean(dim=0))

        Z = torch.stack(Z_list, dim=0)
        return Z

    def _compute_view_level_prior(self, H, C_all, device):
        V, N, D = H.shape
        # 视图级 K 公式：与样本级一致，从 N 个样本中选可信度最高的前 1/2
        if N <= 1:
            K_view = 0
        else:
            K_view = max(1, math.ceil(N / 2))

        Z_prime_list = []
        for v in range(V):
            view_features = H[v]       # (N, D)
            view_cred = C_all[v]       # (N,)

            actual_K = min(K_view, N)
            if actual_K < 2 or N <= 1:
                Z_prime_list.append(view_features.mean(dim=0))
                continue

            # Step 1：按可信度筛选 top-K 个样本
            _, top_indices = torch.topk(view_cred, actual_K)
            pool_features = view_features[top_indices]     # (actual_K, D)

            # Step 2：对筛选出的样本计算余弦相似度矩阵
            norm_feats = F.normalize(pool_features, dim=1)
            sim_matrix = torch.matmul(norm_feats, norm_feats.t())  # (actual_K, actual_K)
            diag_mask = torch.eye(actual_K, device=device).bool()
            sim_matrix.masked_fill_(diag_mask, float('-inf'))

            # Step 3：贪心配对——每次找相似度最高的两个，拼接后屏蔽
            paired_features = []
            active_mask = torch.ones(actual_K, dtype=torch.bool, device=device)

            while active_mask.sum() >= 2:
                if sim_matrix.max() == float('-inf'):
                    break
                flat_idx = torch.argmax(sim_matrix).item()
                idx1 = flat_idx // actual_K
                idx2 = flat_idx % actual_K

                paired_features.append(torch.cat([pool_features[idx1], pool_features[idx2]], dim=0))

                active_mask[idx1] = False
                active_mask[idx2] = False
                sim_matrix[idx1, :] = float('-inf')
                sim_matrix[:, idx1] = float('-inf')
                sim_matrix[idx2, :] = float('-inf')
                sim_matrix[:, idx2] = float('-inf')

            if len(paired_features) > 0:
                fused_stack = torch.stack(paired_features, dim=0)
                z_prime_v = self.view_mi_branch(fused_stack, aggregate=True)
                Z_prime_list.append(z_prime_v)
            else:
                Z_prime_list.append(view_features.mean(dim=0))

        Z_prime = torch.stack(Z_prime_list, dim=0)
        return Z_prime

    def forward(self, x_list, return_loss_components=False):
        device = x_list[0].device if x_list and isinstance(x_list[0], torch.Tensor) else next(self.parameters()).device
        if len(x_list) != self.num_views:
            raise ValueError(f"Expected exactly {self.num_views} input view batches.")
        H_list = []
        for v in range(self.num_views):
            x_v = x_list[v].to(device)
            h_v = self.encoders[v](x_v)
            H_list.append(h_v)
        H = torch.stack(H_list, dim=0)
        C_list = []
        for v in range(self.num_views):
            C_v, c_v, m_v = self.fce(H_list[v])
            C_list.append(C_v)
        C_stack = torch.stack(C_list, dim=0)
        Z = self._compute_sample_level_prior(H, C_stack, device)
        Z_prime = self._compute_view_level_prior(H, C_stack, device)
        Hfused_stack = self.attention_contrastive_module(H, Z, Z_prime)
        teacher_logits_per_view = []
        for v in range(self.num_views):
            t_logits = self.teacher_classifier(Hfused_stack[v])
            teacher_logits_per_view.append(t_logits)
        Hstudent_stack = self.student_adapter(H)
        f, omega = self.dynamic_fusion(Hstudent_stack, C_stack)
        fused_features = self.fusion_transform(f)
        logits = self.classifier(fused_features)
        if return_loss_components:
            return logits, Hfused_stack, Hstudent_stack, C_stack, teacher_logits_per_view
        return logits

    def compute_total_loss(self, logits, labels, Hfused_stack, Hstudent_stack, C_stack,
                           teacher_logits_per_view, lambda_T=0.5, lambda_kd=1.0, label_smoothing=0.0):
        L_S = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        L_T = sum(F.cross_entropy(teacher_logits_per_view[v], labels)
                  for v in range(self.num_views)) / self.num_views
        L_kd = self.distill_loss_fn(Hstudent_stack, Hfused_stack, C_stack)
        # adaptive: scale down lambda_T when teacher is worse than student
        adaptive_lambda_T = lambda_T * (L_S.detach() / (L_T.detach() + 1e-8)).clamp(0.0, 1.0)
        L_total = L_S + adaptive_lambda_T * L_T + lambda_kd * L_kd
        return L_total, L_S, L_T, L_kd

    def inference(self, x_list):
        device = x_list[0].device if x_list and isinstance(x_list[0], torch.Tensor) else next(self.parameters()).device
        H_list = []
        for v in range(self.num_views):
            x_v = x_list[v].to(device)
            h_v = self.encoders[v](x_v)
            H_list.append(h_v)
        C_list = []
        for v in range(self.num_views):
            C_v, _, _ = self.fce(H_list[v])
            C_list.append(C_v)
        C_stack = torch.stack(C_list, dim=0)
        H = torch.stack(H_list, dim=0)
        Hstudent_stack = self.student_adapter(H)
        f, omega = self.dynamic_fusion(Hstudent_stack, C_stack)
        fused_features = self.fusion_transform(f)
        logits = self.classifier(fused_features)
        return logits