import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
z = transform.inv(y)
assert y.shape == x.shape
assert y.dtype == x.dtype
assert z.shape == x.shape
assert z.dtype == x.dtype
assert transform.inv.inv is transform
assert torch.all(z > 0)