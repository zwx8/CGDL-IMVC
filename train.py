import os
import argparse
import math
import numpy as np
import scipy.io as sio
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from sklearn.metrics import f1_score
from sklearn.preprocessing import MinMaxScaler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.model_selection import StratifiedShuffleSplit
import warnings
import copy

from model import TeacherStudentMultiViewClassifier


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        assert smoothing < 1.0
        self.smoothing = smoothing
        self.confidence = 1. - smoothing

    def forward(self, x, target):
        logprobs = F.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


warnings.simplefilter("ignore", category=FutureWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FEATURES_ROOT = os.path.join(SCRIPT_DIR, "dataset")

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='Scene15',
                    choices=['Scene15', 'Animal', 'Caltech101_20', 'LandUse_21'])
parser.add_argument('--features-root', type=str, default=DEFAULT_FEATURES_ROOT)
parser.add_argument('--data-root', type=str, default='./dataset/15Scene')
parser.add_argument('--batch-size', type=int, default=256)
parser.add_argument('--epochs', type=int, default=150)
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--lr-base', type=float, default=2e-4)
parser.add_argument('--lr-min', type=float, default=1e-5)
parser.add_argument('--attn-dropout', type=float, default=0.4)
parser.add_argument('--num-workers', type=int, default=0)
parser.add_argument('--save-dir', type=str, default='./checkpoints-st-kfold')
parser.add_argument('--backend', type=str, default='nccl')
parser.add_argument('--feature-dim', type=int, default=512)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--lambda-T', type=float, default=0.5)
parser.add_argument('--lambda-kd', type=float, default=1.0)
parser.add_argument('--fusion-alpha', type=float, default=1.0)
parser.add_argument('--lambda-cred', type=float, default=0.5)
parser.add_argument('--teacher-lr-mult', type=float, default=None)

args = parser.parse_args()

import random

seed = args.seed

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

DATASET_NAME = args.dataset
FEATURES_ROOT = args.features_root
ROOT_DIR = args.data_root
BATCH_SIZE = args.batch_size
TOTAL_EPOCHS = args.epochs
LR_NEW = args.lr
LR_BASE = args.lr_base
ATTN_DROPOUT_RATE = args.attn_dropout
NUM_WORKERS = args.num_workers
SAVE_DIR = args.save_dir
feature_dim = args.feature_dim
NUM_HEADS = 8
KERNEL_SIZE_LARGE = 3
HIDDEN_DIM = 256
ENC_DROPOUT = 0.4
FUSION_ALPHA = args.fusion_alpha
LAMBDA_CRED = args.lambda_cred
DISTILL_BETA = 0.2
MIN_LR = args.lr_min

os.makedirs(SAVE_DIR, exist_ok=True)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

DATASET_CONFIGS = {
    'Scene15': {
        'num_views': 3,
        'view_names': ['LBP', 'GIST', 'PHOG'],
        'combined_dim': 327,
        'single_dims': [26, 256, 45],
        'feature_file': 'scene15_mtv.mat',
        'label_file': 'N/A',
    },
    'Animal': {
        'num_views': 3,
        'view_names': ['View1', 'View2', 'View3'],
        'single_dims': [],
        'combined_dim': -1,
        'feature_file': 'animal.mat',
        'label_file': 'N/A',
    },
    'Caltech101_20': {
        'num_views': 6,
        'view_names': ['Gabor', 'WM', 'CENTRIST', 'HOG', 'GIST', 'LBP'],
        'single_dims': [48, 40, 254, 1984, 512, 928],
        'combined_dim': 48 + 40 + 254 + 1984 + 512 + 928,
        'feature_file': 'Caltech101-20.mat',
        'label_file': 'N/A',
    },
    'LandUse_21': {
        'num_views': 3,
        'view_names': ['View1', 'View2', 'View3'],
        'single_dims': [],
        'combined_dim': -1,
        'feature_file': 'LandUse_21.mat',
        'label_file': 'N/A',
    },

}

config = DATASET_CONFIGS.get(DATASET_NAME)
if config is None:
    raise ValueError(f"Unknown dataset: {DATASET_NAME}")

num_views = config['num_views']
view_names = config['view_names']

DATASET_HPARAMS = {
    'Scene15': {
        'epochs': 125,
    'eval_interval': 10,
    'lr_new': 1.2e-3,
    'lr_base': 2.5e-4,
    'lr_min': 5e-5,
    'batch_size': 32,
    'label_smooth': 0.10,
    'lambda_T': 0.5,
    'lambda_kd': 0.30,
    'weight_decay': 2.0e-3,
    'teacher_lr_mult': 1.0,
    },
    'Animal': {
        'epochs': 220,
        'eval_interval': 10,
        'lr_new': 8e-4,
        'lr_base': 1.5e-4,
        'lr_min': 1e-5,
        'batch_size': 128,
        'label_smooth': 0.15,
        'lambda_T': 0.6,
        'lambda_kd': 0.15,
        'weight_decay': 3e-3,
        'teacher_lr_mult': 1.0,
    },
    'Caltech101_20': {
        'epochs': 100,
    'eval_interval': 10,
    'lr_new': 1.5e-3,
    'lr_base': 2.0e-4,
    'lr_min': 1e-5,
    'batch_size': 128,
    'label_smooth': 0.12,
    'lambda_T': 0.3,
    'lambda_kd': 0.05,
    'weight_decay': 1.2e-3,
    'teacher_lr_mult': 1.0,
    },
    'LandUse_21': {
     'epochs': 280,
    'eval_interval': 10,
    'lr_new': 1.0e-3,
    'lr_base': 2.5e-4,
    'lr_min': 5e-5,
    'batch_size': 64,
    'label_smooth': 0.10,
    'lambda_T': 0.45,
    'lambda_kd': 0.08,
    'weight_decay': 2.0e-3,
    'teacher_lr_mult': 1.0,
},
}

hp = DATASET_HPARAMS.get(DATASET_NAME, {})
TOTAL_EPOCHS = hp.get('epochs', TOTAL_EPOCHS)
LR_NEW = hp.get('lr_new', LR_NEW)
LR_BASE = hp.get('lr_base', LR_BASE)
MIN_LR = hp.get('lr_min', MIN_LR)
BATCH_SIZE = hp.get('batch_size', BATCH_SIZE)
LABEL_SMOOTHING = hp.get('label_smooth', 0.15)
LAMBDA_T = hp.get('lambda_T', args.lambda_T)
LAMBDA_KD = hp.get('lambda_kd', args.lambda_kd)
WEIGHT_DECAY = hp.get('weight_decay', 5e-3)
TEACHER_LR_MULT = args.teacher_lr_mult if args.teacher_lr_mult is not None else hp.get('teacher_lr_mult', 1.0)
USE_EMA = hp.get('use_ema', False)
EVAL_INTERVAL = hp.get('eval_interval', 50)
WARMUP_EPOCHS = hp.get('warmup_epochs', 0)
WARMUP_START_FACTOR = hp.get('warmup_start_factor', 0.1)


def apply_dataset_lr_schedule(optimizer, dataset_name, epoch, lr_base, lr_new, teacher_lr_mult=1.0):
    if dataset_name != 'LandUse_21':
        return

    current_epoch = epoch + 1
    if current_epoch <= 40:
        base_lr = lr_base
        new_lr = lr_new
    elif current_epoch <= 90:
        base_lr = lr_base * 0.8
        new_lr = lr_new * 0.5
    else:
        base_lr = lr_base * 0.5
        new_lr = lr_new * 0.2

    optimizer.param_groups[0]['lr'] = base_lr
    if len(optimizer.param_groups) > 1:
        optimizer.param_groups[1]['lr'] = new_lr
    if len(optimizer.param_groups) > 2:
        optimizer.param_groups[2]['lr'] = new_lr * teacher_lr_mult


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
            if DATASET_NAME not in ['Scene15', 'Animal', 'Caltech101_20', 'LandUse_21']:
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


def validate(model, dataloader, device, world_size):
    model.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for views, labels in dataloader:
            views = [v.to(device) for v in views]
            labels = labels.to(device)
            model_to_use = model.module if isinstance(model, DDP) else model
            logits = model_to_use.inference(views)
            _, predicted = torch.max(logits, 1)
            total_correct += (predicted == labels).sum().item()
            total_samples += labels.size(0)

    if world_size > 1:
        metrics = torch.tensor([total_correct, total_samples], dtype=torch.long, device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        total_correct, total_samples = metrics.tolist()

    accuracy = total_correct / total_samples if total_samples > 0 else 0.0
    return accuracy


def load_and_combine_data(features_root, config, dataset_name):
    feature_tensors = []

    if dataset_name == 'Scene15':
        mat_path = os.path.join(features_root, config['feature_file'])
        if not os.path.isfile(mat_path):
            raise FileNotFoundError(f"Scene15 官方 .mat 文件未找到: {mat_path}")

        data = sio.loadmat(mat_path)
        data_X = data['X'][0]
        data_Y = data['gt']

        feature_tensors = []
        for v in range(len(data_X)):
            Xv = data_X[v]
            if Xv.shape[0] < Xv.shape[1]:
                Xv = Xv.T
            scaler = MinMaxScaler((0, 1))
            Xv = scaler.fit_transform(Xv.astype(np.float32))
            feature_tensors.append(torch.from_numpy(Xv).float())

        all_labels_np = np.squeeze(data_Y).astype(np.int64)
        if all_labels_np.min() == 1:
            all_labels_np -= 1

    elif dataset_name == 'Animal':
        mat_path = os.path.join(features_root, config['feature_file'])
        if not os.path.isfile(mat_path):
            raise FileNotFoundError(f"Animal .mat 文件未找到: {mat_path}")

        data = sio.loadmat(mat_path)
        if 'X' not in data or not ('Y' in data or 'gt' in data):
            raise KeyError(f"Animal.mat 中缺少 'X' 或 'Y/gt' 键: {list(data.keys())}")

        data_X = data['X'][0]
        data_Y = data['Y'] if 'Y' in data else data['gt']

        all_labels_np = np.squeeze(data_Y).astype(np.int64)
        if all_labels_np.min() == 1:
            all_labels_np -= 1

        num_total = all_labels_np.shape[0]
        feature_tensors = []
        for v in range(len(data_X)):
            Xv = np.array(data_X[v])
            if Xv.ndim != 2:
                raise ValueError(f"Animal 视图 {v} 的特征维度不是二维矩阵: {Xv.shape}")
            if Xv.shape[0] == num_total:
                pass
            elif Xv.shape[1] == num_total:
                Xv = Xv.T
            else:
                raise ValueError(f"Animal 视图 {v} 的形状 {Xv.shape} 与标签数量 ({num_total}) 不匹配。")
            scaler = MinMaxScaler((0, 1))
            Xv = scaler.fit_transform(Xv.astype(np.float32))
            feature_tensors.append(torch.from_numpy(Xv).float())

    elif dataset_name == 'Caltech101_20':
        mat_path = os.path.join(features_root, config['feature_file'])
        if not os.path.isfile(mat_path):
            raise FileNotFoundError(f"Caltech101-20 .mat 文件未找到: {mat_path}")

        data = sio.loadmat(mat_path)
        if 'X' not in data or not ('Y' in data or 'gt' in data):
            raise KeyError(f"Caltech101-20.mat 中缺少 'X' 或 'Y/gt' 键: {list(data.keys())}")

        data_X = data['X'][0]
        data_Y = data['Y'] if 'Y' in data else data['gt']

        all_labels_np = np.squeeze(data_Y).astype(np.int64)
        if all_labels_np.min() == 1:
            all_labels_np -= 1

        num_total = all_labels_np.shape[0]
        feature_tensors = []
        for v in range(len(data_X)):
            Xv = np.array(data_X[v])
            if Xv.ndim != 2:
                raise ValueError(f"Caltech101_20 视图 {v} 的特征维度不是二维矩阵: {Xv.shape}")
            if Xv.shape[0] == num_total:
                pass
            elif Xv.shape[1] == num_total:
                Xv = Xv.T
            else:
                raise ValueError(f"Caltech101_20 视图 {v} 的形状 {Xv.shape} 与标签数量 ({num_total}) 不匹配。")
            scaler = MinMaxScaler((0, 1))
            Xv = scaler.fit_transform(Xv.astype(np.float32))
            feature_tensors.append(torch.from_numpy(Xv).float())

    elif dataset_name == 'LandUse_21':
        mat_path = os.path.join(features_root, config['feature_file'])
        if not os.path.isfile(mat_path):
            raise FileNotFoundError(f"LandUse_21 .mat 文件未找到: {mat_path}")

        data = sio.loadmat(mat_path)
        if 'X' not in data or not ('Y' in data or 'gt' in data):
            raise KeyError(f"LandUse_21.mat 中缺少 'X' 或 'Y/gt' 键: {list(data.keys())}")

        data_X = data['X'][0]
        data_Y = data['Y'] if 'Y' in data else data['gt']

        all_labels_np = np.squeeze(data_Y).astype(np.int64)
        if all_labels_np.min() == 1:
            all_labels_np -= 1

        num_total = all_labels_np.shape[0]
        feature_tensors = []
        for v in range(len(data_X)):
            Xv = np.array(data_X[v])
            if Xv.ndim != 2:
                raise ValueError(f"LandUse_21 视图 {v} 的特征维度不是二维矩阵: {Xv.shape}")
            if Xv.shape[0] == num_total:
                pass
            elif Xv.shape[1] == num_total:
                Xv = Xv.T
            else:
                raise ValueError(f"LandUse_21 视图 {v} 的形状 {Xv.shape} 与标签数量 ({num_total}) 不匹配。")
            scaler = MinMaxScaler((0, 1))
            Xv = scaler.fit_transform(Xv.astype(np.float32))
            feature_tensors.append(torch.from_numpy(Xv).float())


    else:
        raise ValueError(f"未知的数据集名称: {dataset_name}")

    N = feature_tensors[0].shape[0]
    for feat in feature_tensors:
        if feat.shape[0] != N:
            raise ValueError("不同视图的样本数不一致。")

    if N != len(all_labels_np):
        raise ValueError(f"特征样本数 ({N}) 与标签数量 ({len(all_labels_np)}) 不匹配。")

    input_dims = [f.shape[1] for f in feature_tensors]
    num_classes = int(np.max(all_labels_np) + 1)

    return feature_tensors, all_labels_np, input_dims, num_classes


def single_proc_eval(model_ref, dataloader, device):
    model_ref.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for views, labels in dataloader:
            views = [v.to(device) for v in views]
            labels = labels.to(device)
            logits = model_ref.inference(views)
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    all_preds_local = torch.cat(all_preds)
    all_labels_local = torch.cat(all_labels)

    total_correct = (all_preds_local == all_labels_local).sum().item()
    total_samples = len(all_labels_local)
    final_acc = total_correct / total_samples if total_samples > 0 else 0.0
    f1_macro = f1_score(all_labels_local.numpy(), all_preds_local.numpy(), average='macro')
    total_params = sum(p.numel() for p in model_ref.parameters() if p.requires_grad)

    return final_acc, f1_macro, total_params


def main():
    global num_views
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    global_rank = int(os.environ.get('RANK', '0'))
    use_cuda = torch.cuda.is_available()

    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = torch.device('cpu')

    if world_size > 1:
        dist.init_process_group(backend=args.backend)

    if dist.is_available() and dist.is_initialized():
        is_main = (dist.get_rank() == 0)
    else:
        is_main = True

    if is_main:
        print(f"--- 1. Loading features for {DATASET_NAME} 10-Run Random Validation ---")

    try:
        all_features_tensors, all_labels_np, input_dims, num_classes = load_and_combine_data(FEATURES_ROOT, config, DATASET_NAME)
    except Exception as e:
        if is_main:
            print(f"Error during data loading: {e}")
            if world_size > 1: dist.destroy_process_group()
            return

    num_views = len(input_dims)
    base_dataset = FullFeatureSceneDataset(all_features_tensors, torch.from_numpy(all_labels_np))

    if is_main:
        print(f"Loaded dataset: {len(base_dataset)} samples, {num_views} views")
        print(f"  Input dims: {input_dims}, Num classes: {num_classes}")
        print(f"  [Hyperparam] LR_NEW={LR_NEW:.2e}, LR_BASE={LR_BASE:.2e}, MIN_LR={MIN_LR:.2e}")
        print(f"  [Hyperparam] lambda_T={LAMBDA_T}, lambda_kd={LAMBDA_KD}")
        print(f"  [Hyperparam] fusion_alpha={FUSION_ALPHA}, lambda_cred={LAMBDA_CRED}, distill_beta={DISTILL_BETA}")
        print(f"  [Model]      feature_dim={feature_dim}, hidden_dim={HIDDEN_DIM}, kernel={KERNEL_SIZE_LARGE}, "
              f"enc_dropout={ENC_DROPOUT}, attn_dropout={ATTN_DROPOUT_RATE}")
        print("--- 2. Starting 10-Run Random Validation (80/20 split) ---")

    n_runs = 10
    sss = StratifiedShuffleSplit(n_splits=n_runs, test_size=0.2, random_state=args.seed)
    fold_results = {'accuracy': [], 'f1_macro': []}

    for run_idx, (train_idx, test_idx) in enumerate(sss.split(np.zeros(len(base_dataset)), all_labels_np)):
        if is_main:
            print(f"\n======== Run {run_idx + 1}/{n_runs} (Train/Test: {len(train_idx)}/{len(test_idx)}) ========")

        train_subset = Subset(base_dataset, train_idx)
        test_subset = Subset(base_dataset, test_idx)

        if world_size > 1:
            per_proc_batch = max(1, BATCH_SIZE // world_size)
            train_sampler = DistributedSampler(train_subset, num_replicas=world_size, rank=global_rank, shuffle=True)
            test_sampler = DistributedSampler(test_subset, num_replicas=world_size, rank=global_rank, shuffle=False)
            dataloader_train = DataLoader(train_subset, batch_size=per_proc_batch, sampler=train_sampler,
                                         num_workers=NUM_WORKERS, pin_memory=True, drop_last=True, collate_fn=features_collate_fn)
            dataloader_test = DataLoader(test_subset, batch_size=per_proc_batch, sampler=test_sampler,
                                         num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=features_collate_fn)
        else:
            per_proc_batch = BATCH_SIZE
            dataloader_train = DataLoader(train_subset, batch_size=per_proc_batch, shuffle=True,
                                         num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=features_collate_fn)
            dataloader_test = DataLoader(test_subset, batch_size=per_proc_batch, shuffle=False,
                                         num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=features_collate_fn)

        if is_main:
            dataloader_test_full = DataLoader(test_subset, batch_size=per_proc_batch, shuffle=False,
                                             num_workers=NUM_WORKERS, pin_memory=True, drop_last=False, collate_fn=features_collate_fn)
        else:
            dataloader_test_full = None

        model = TeacherStudentMultiViewClassifier(
            num_views=num_views,
            input_dims_per_view=input_dims,
            num_samples=per_proc_batch,
            num_classes=num_classes,
            feature_dim=feature_dim,
            hidden_dim=HIDDEN_DIM,
            kernel_size=KERNEL_SIZE_LARGE,
            num_heads=NUM_HEADS,
            attn_dropout_rate=ATTN_DROPOUT_RATE,
            fusion_alpha=FUSION_ALPHA,
            lambda_cred=LAMBDA_CRED,
            distill_beta=DISTILL_BETA,
        ).to(device)

        if world_size > 1:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                        broadcast_buffers=False, find_unused_parameters=True)

        model_ref = model.module if world_size > 1 else model

        ema_base_decay = 0.999
        ema_state_dict = None
        ema_step_count = 0
        if USE_EMA:
            ema_state_dict = {k: v.detach().clone() for k, v in model_ref.state_dict().items()}
            if is_main:
                print(f"  [EMA] enabled, base_decay={ema_base_decay}, dynamic warmup schedule")

        @torch.no_grad()
        def update_ema_state(ema_sd, live_model, base_decay, step):
            decay = min(base_decay, (1.0 + step) / (10.0 + step))
            msd = live_model.state_dict()
            for k in ema_sd.keys():
                if ema_sd[k].dtype.is_floating_point:
                    ema_sd[k].mul_(decay).add_(msd[k].data, alpha=1.0 - decay)
                else:
                    ema_sd[k].copy_(msd[k].data)

        teacher_prefixes = ('mi_modules.', 'attention_contrastive_module.', 'teacher_classifier.')

        def _is_teacher_param(name):
            return any(name.startswith(pfx) for pfx in teacher_prefixes)

        base_lr_params = [p for name, p in model_ref.named_parameters()
                          if p.requires_grad and name.startswith('encoders.')]
        teacher_lr_params = [p for name, p in model_ref.named_parameters()
                             if p.requires_grad and _is_teacher_param(name)]
        new_lr_params = [p for name, p in model_ref.named_parameters()
                         if p.requires_grad
                         and not name.startswith('encoders.')
                         and not _is_teacher_param(name)]

        teacher_lr_init = LR_NEW * TEACHER_LR_MULT
        param_groups = [
            {'params': base_lr_params, 'lr': LR_BASE},
            {'params': new_lr_params, 'lr': LR_NEW},
            {'params': teacher_lr_params, 'lr': teacher_lr_init},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
        if is_main:
            n_base = sum(p.numel() for p in base_lr_params)
            n_new = sum(p.numel() for p in new_lr_params)
            n_teacher = sum(p.numel() for p in teacher_lr_params)
            print(f"  [Optim] param groups: base={n_base} (lr={LR_BASE:.2e}) | "
                  f"student_new={n_new} (lr={LR_NEW:.2e}) | "
                  f"teacher={n_teacher} (lr={teacher_lr_init:.2e}, mult={TEACHER_LR_MULT}x)")

        use_dataset_lr_schedule = False
        if use_dataset_lr_schedule:
            scheduler = None
        else:
            T_MAX_PERIOD = TOTAL_EPOCHS
            if WARMUP_EPOCHS > 0:
                warmup = LinearLR(optimizer, start_factor=WARMUP_START_FACTOR,
                                  end_factor=1.0, total_iters=WARMUP_EPOCHS)
                cosine = CosineAnnealingLR(optimizer,
                                           T_max=max(1, T_MAX_PERIOD - WARMUP_EPOCHS),
                                           eta_min=MIN_LR)
                scheduler = SequentialLR(optimizer,
                                         schedulers=[warmup, cosine],
                                         milestones=[WARMUP_EPOCHS])
                if is_main:
                    print(f"  [Sched] Warmup({WARMUP_EPOCHS}ep, start={WARMUP_START_FACTOR}x) + "
                          f"Cosine(T={T_MAX_PERIOD - WARMUP_EPOCHS}, eta_min={MIN_LR:.2e})")
            else:
                scheduler = CosineAnnealingLR(optimizer, T_max=T_MAX_PERIOD, eta_min=MIN_LR)

        final_acc = 0.0
        final_f1 = 0.0

        for epoch in range(TOTAL_EPOCHS):
            model.train()
            if world_size > 1: train_sampler.set_epoch(epoch)

            total_ls_local = 0.0
            total_lt_local = 0.0
            total_lkd_local = 0.0
            total_samples_local = 0

            if use_dataset_lr_schedule:
                apply_dataset_lr_schedule(optimizer, DATASET_NAME, epoch, LR_BASE, LR_NEW, TEACHER_LR_MULT)

            current_lr = optimizer.param_groups[1]['lr'] if len(optimizer.param_groups) > 1 else optimizer.param_groups[0]['lr']
            teacher_current_lr = optimizer.param_groups[2]['lr'] if len(optimizer.param_groups) > 2 else current_lr

            pbar = tqdm(dataloader_train,
                        desc=f"Run {run_idx+1}/{n_runs} E{epoch+1}/{TOTAL_EPOCHS} "
                             f"(LR: {current_lr:.2e}, T-LR: {teacher_current_lr:.2e})",
                        disable=not is_main)
            for views, labels in pbar:
                optimizer.zero_grad()
                views = [v.to(device) for v in views]
                labels = labels.to(device)

                logits, Hfused_stack, Hstudent_stack, C_stack, teacher_logits_per_view = model_ref(views, return_loss_components=True)

                L_total, L_S, L_T, L_kd = model_ref.compute_total_loss(
                    logits, labels, Hfused_stack, Hstudent_stack, C_stack,
                    teacher_logits_per_view, lambda_T=LAMBDA_T, lambda_kd=LAMBDA_KD,
                    label_smoothing=LABEL_SMOOTHING
                )

                L_total.backward()
                optimizer.step()

                if ema_state_dict is not None:
                    ema_step_count += 1
                    update_ema_state(ema_state_dict, model_ref, ema_base_decay, ema_step_count)

                bsz = labels.size(0)
                total_ls_local += L_S.item() * bsz if isinstance(L_S, torch.Tensor) else L_S * bsz
                total_lt_local += L_T.item() * bsz if isinstance(L_T, torch.Tensor) else L_T * bsz
                total_lkd_local += L_kd.item() * bsz if isinstance(L_kd, torch.Tensor) else L_kd * bsz
                total_samples_local += bsz

                if is_main:
                    pbar.set_postfix({
                        "L_S": f"{L_S.item() if isinstance(L_S, torch.Tensor) else L_S:.4f}",
                        "L_T": f"{L_T.item() if isinstance(L_T, torch.Tensor) else L_T:.4f}",
                        "L_kd": f"{L_kd.item() if isinstance(L_kd, torch.Tensor) else L_kd:.4f}",
                    })

            if scheduler is not None:
                scheduler.step()

            if world_size > 1:
                metrics = torch.tensor([total_ls_local, total_lt_local, total_lkd_local, total_samples_local],
                                       dtype=torch.float, device=device)
                dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
                total_ls_global, total_lt_global, total_lkd_global, total_samples_global = metrics.tolist()
                avg_ls = total_ls_global / total_samples_global
                avg_lt = total_lt_global / total_samples_global
                avg_lkd = total_lkd_global / total_samples_global
            else:
                avg_ls = total_ls_local / total_samples_local
                avg_lt = total_lt_local / total_samples_local
                avg_lkd = total_lkd_local / total_samples_local

            if is_main:
                print(f"  [Train] Avg L_S: {avg_ls:.4f} | Avg L_T: {avg_lt:.4f} | Avg L_kd: {avg_lkd:.4f}")

            should_eval = ((epoch + 1) % EVAL_INTERVAL == 0) or ((epoch + 1) == TOTAL_EPOCHS)
            if should_eval:
                if is_main:
                    model_to_eval = model.module if isinstance(model, DDP) else model
                    live_acc, live_f1, total_params = single_proc_eval(model_to_eval, dataloader_test_full, device)
                    monitor_t_lr = optimizer.param_groups[2]['lr'] if len(optimizer.param_groups) > 2 else optimizer.param_groups[1]['lr']

                    if ema_state_dict is not None:
                        live_backup = {k: v.detach().clone() for k, v in model_to_eval.state_dict().items()}
                        model_to_eval.load_state_dict(ema_state_dict)
                        ema_acc, ema_f1, _ = single_proc_eval(model_to_eval, dataloader_test_full, device)
                        model_to_eval.load_state_dict(live_backup)
                        print(f"  [Monitor] Epoch {epoch+1:02d} | Live Acc={live_acc*100:.2f}% | EMA Acc={ema_acc*100:.2f}% | "
                              f"LR={optimizer.param_groups[1]['lr']:.2e} | T-LR={monitor_t_lr:.2e}")
                        if (epoch + 1) == TOTAL_EPOCHS:
                            final_acc = ema_acc
                            final_f1 = ema_f1
                    else:
                        print(f"  [Monitor] Epoch {epoch+1:02d} | Test Acc={live_acc*100:.2f}% | "
                              f"LR={optimizer.param_groups[1]['lr']:.2e} | T-LR={monitor_t_lr:.2e}")
                        if (epoch + 1) == TOTAL_EPOCHS:
                            final_acc = live_acc
                            final_f1 = live_f1

                if world_size > 1:
                    dist.barrier()

        fold_results['accuracy'].append(final_acc)
        fold_results['f1_macro'].append(final_f1)

        if is_main:
            print(f"  Run {run_idx + 1} Final: Acc={final_acc*100:.2f}%, Macro F1={final_f1*100:.2f}%")

    if is_main:
        print("\n" + "="*50)
        print("  10-Run Random Validation Final Results")

        accs = np.array(fold_results['accuracy'])
        f1s = np.array(fold_results['f1_macro'])

        try:
            total_params_val = total_params
        except NameError:
            total_params_val = float('nan')

        print(f"Final Test Accuracy: {np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}%")
        print(f"Macro F1-score: {np.mean(f1s)*100:.2f}% +/- {np.std(f1s)*100:.2f}%")
        print(f"Trainable Parameters: {total_params_val/1e6:.2f} M" if not math.isnan(total_params_val) else "Trainable Parameters: N/A")
        print("="*50)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()