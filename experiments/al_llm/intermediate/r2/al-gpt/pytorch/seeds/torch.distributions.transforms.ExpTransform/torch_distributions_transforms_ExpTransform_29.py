import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor(0.0, dtype=torch.float32)
transform = ExpTransform(cache_size=0)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
assert torch.isclose(y, torch.tensor(1.0))
assert torch.isclose(log_det, torch.tensor(0.0))
assert y.ndim == 0
assert log_det.ndim == 0
assert torch.isfinite(y)
print(y.item(), log_det.item())
