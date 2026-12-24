import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-3.0, 0.0, 0.5, 4.0], dtype=torch.float64)
transform = ExpTransform(cache_size=0)
y = transform(x)
assert torch.allclose(y, torch.exp(x))
assert y.dtype == torch.float64
assert y.shape == (4,)
assert torch.all(y > 0)
assert torch.allclose(transform.inv(y), x)
assert torch.allclose(transform.log_abs_det_jacobian(x, y), x)
