import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
transform = ExpTransform(cache_size=0)
inv_transform = transform.inv
y = inv_transform(x)
z = transform(y)
print(torch.allclose(z, x))
print(inv_transform.inv is transform)
print(y)
print(z)
