import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([-2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
print("y:", y)
log_det = transform.log_abs_det_jacobian(x, y)
print("log_det:", log_det)

assert torch.isfinite(log_det).all()
print("finite")
