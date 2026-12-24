import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
print("y:", y)
print("log_det:", log_det)
assert y.shape == x.shape
assert torch.allclose(y, torch.exp(x))
assert torch.allclose(log_det, x)
print("ok")
