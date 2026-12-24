import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
transform = ExpTransform(cache_size=1)
y = transform(x)
expected = torch.exp(x)
assert y.shape == expected.shape
assert torch.allclose(y, expected)
print("input shape:", x.shape)
print("output shape:", y.shape)
print("forward shape inferred:", y.shape)
