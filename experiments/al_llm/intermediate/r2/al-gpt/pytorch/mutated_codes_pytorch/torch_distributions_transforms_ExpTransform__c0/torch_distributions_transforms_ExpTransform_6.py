import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[-2.0, -0.5], [0.5, 2.0]], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert torch.allclose(y, torch.exp(x))
assert y.shape == (2, 2)
assert torch.all(y > 0)
assert torch.allclose(transform.inv(y), x)
assert torch.allclose(transform.log_abs_det_jacobian(x, y), x)
assert torch.isfinite(y).all()
