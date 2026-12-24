import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.5, 1.5], [-0.5, -1.5]], dtype=torch.float64)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
assert log_det.dtype == torch.float64
assert log_det.shape == x.shape
assert torch.allclose(log_det, x)
assert torch.allclose(y, torch.exp(x))
print(log_det)
