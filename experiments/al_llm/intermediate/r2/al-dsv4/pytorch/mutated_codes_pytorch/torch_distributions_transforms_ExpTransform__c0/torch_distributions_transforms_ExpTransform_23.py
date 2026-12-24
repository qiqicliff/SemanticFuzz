import torch
from torch.distributions.transforms import ExpTransform

x = torch.randn(2, 3, 4)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert y.shape == x.shape
assert torch.allclose(transform.inv(y), x)
print("input shape:", x.shape)
print("output shape:", y.shape)
print("inverse shape:", transform.inv(y).shape)
print("forward shape preserved:", y.shape == x.shape)
