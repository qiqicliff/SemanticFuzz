import torch
from torch.distributions.transforms import ExpTransform

x = torch.randn(2, 3)
transform = ExpTransform(cache_size=0)
y = transform(x)

assert y.shape == transform.forward_shape(x.shape)
assert y.shape == (2, 3)
assert torch.allclose(y, torch.exp(x))

print(y.shape)
