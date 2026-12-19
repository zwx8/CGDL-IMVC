import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model import TeacherStudentMultiViewClassifier

torch.manual_seed(42)
m = TeacherStudentMultiViewClassifier(num_views=3, input_dims_per_view=[5, 6, 7], num_samples=4, num_classes=3, feature_dim=32, hidden_dim=16, kernel_size=3, num_heads=8, attn_dropout_rate=0.4)
x = [torch.randn(4, d) for d in [5, 6, 7]]
y = torch.tensor([0, 1, 2, 0])
z, teacher, student, c, tl = m(x, return_loss_components=True)
loss, *_ = m.compute_total_loss(z, y, teacher, student, c, tl)
assert z.shape == (4, 3) and torch.isfinite(loss)
loss.backward()
m.eval()
with torch.no_grad():
    torch.testing.assert_close(m(x), m.inference(x))
print('Synthetic forward/backward and inference smoke test passed.')
