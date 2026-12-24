import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
z = transform.inv(y)
assert torch.allclose(z, x)
assert torch.allclose(y, torch.exp(x))
print(y)
print(z)
print(torch.mean(y))
