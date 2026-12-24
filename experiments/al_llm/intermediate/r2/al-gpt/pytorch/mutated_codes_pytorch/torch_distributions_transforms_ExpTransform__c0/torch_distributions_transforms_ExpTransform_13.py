import torch
from torch.distributions.transforms import ExpTransform

x = torch.randn(2, 3, dtype=torch.float32)
transform = ExpTransform(cache_size=0)
y = transform(x)
inverse = transform.inv(y)
assert inverse.shape == y.shape
assert torch.allclose(inverse, x)
assert torch.all(y > 0)
print(y.shape)
