import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[-2.0, 0.0, 2.0]], dtype=torch.float64)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert y.shape == x.shape
assert y.dtype == x.dtype
assert torch.allclose(y, torch.exp(x))
assert transform.forward_shape(x.shape) == x.shape
assert torch.all(y > 0)
assert torch.isfinite(y).all()
