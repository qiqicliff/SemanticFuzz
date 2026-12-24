import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert y.shape == x.shape
assert torch.allclose(y, torch.exp(x))
print("input shape:", x.shape)
print("output shape:", y.shape)
print("exp values:", y)
print("test passed")
