import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
z = transform.inv(y)
print(torch.allclose(z, x))
print(transform.inv.inv is transform)
print(y)
print(z)
print(transform.cache_size)
