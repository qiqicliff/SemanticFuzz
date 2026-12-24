import torch
from torch.distributions.transforms import ExpTransform

x = torch.randn(4, 5)
transform = ExpTransform(cache_size=1)
y = transform(x)
expected = torch.exp(x)
assert y.shape == expected.shape
assert torch.allclose(y, expected)
print("input shape:", x.shape)
print("output shape:", y.shape)
print("shape preserved:", y.shape == x.shape)
