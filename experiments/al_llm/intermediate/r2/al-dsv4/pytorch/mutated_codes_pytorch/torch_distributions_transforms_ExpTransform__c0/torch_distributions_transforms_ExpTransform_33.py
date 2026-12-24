import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64)
transform = ExpTransform(cache_size=0)
y = transform(x)
print("y:", y)
log_det = transform.log_abs_det_jacobian(x, y)
print("log_det:", log_det)

assert torch.allclose(log_det, x)
print("ok")
