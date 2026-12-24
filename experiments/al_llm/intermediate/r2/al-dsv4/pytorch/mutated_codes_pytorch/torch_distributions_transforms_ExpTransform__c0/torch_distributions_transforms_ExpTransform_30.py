import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([-2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=2)
y = transform(x)
x_roundtrip = transform.inv(y)
assert torch.allclose(x_roundtrip, x)
assert transform.inv.inv is transform
print(x_roundtrip)
print(y)
print(transform.cache_size)
