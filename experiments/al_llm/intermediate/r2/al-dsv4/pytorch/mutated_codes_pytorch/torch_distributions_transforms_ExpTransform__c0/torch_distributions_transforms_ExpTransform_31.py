import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
transform = ExpTransform(cache_size=3)
y = transform.inv(x)
x_recovered = transform(y)
print(torch.allclose(x_recovered, x))
print(transform.inv.inv is transform)
print(y)
print(x_recovered)
print(transform.cache_size)
