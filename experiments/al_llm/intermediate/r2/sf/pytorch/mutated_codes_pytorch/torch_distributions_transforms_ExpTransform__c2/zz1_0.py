import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert y.shape == x.shape
assert y.dtype == x.dtype
assert torch.all(y > 0)
z = transform.inv(y)
assert z.shape == y.shape
assert z.dtype == y.dtype
assert torch.allclose(z, x, atol=1e-06)
