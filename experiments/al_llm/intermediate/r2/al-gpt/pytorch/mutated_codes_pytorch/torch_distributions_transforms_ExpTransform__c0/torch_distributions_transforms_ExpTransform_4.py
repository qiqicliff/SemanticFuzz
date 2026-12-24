import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert torch.allclose(y, torch.exp(x))
assert y.shape == x.shape
assert y.dtype == x.dtype
assert torch.isfinite(y).all()
assert torch.all(y > 0)
assert torch.allclose(transform.inv(y), x)
assert torch.allclose(transform.log_abs_det_jacobian(x, y), x)
