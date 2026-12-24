import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-3.0, 0.0, 3.0], dtype=torch.float32)
transform = ExpTransform(cache_size=0)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
assert torch.allclose(log_det, x)
assert torch.all(y > 0)
assert torch.allclose(y, torch.exp(x))
print(log_det)
