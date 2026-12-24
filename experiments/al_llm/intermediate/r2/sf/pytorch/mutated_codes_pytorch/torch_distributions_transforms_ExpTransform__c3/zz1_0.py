import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
x_recovered = transform.inv(y)
assert y.shape == x.shape
assert y.dtype == x.dtype
assert torch.all(y > 0)
assert x_recovered.shape == x.shape
assert x_recovered.dtype == x.dtype
assert torch.allclose(x, x_recovered, atol=1e-06)
