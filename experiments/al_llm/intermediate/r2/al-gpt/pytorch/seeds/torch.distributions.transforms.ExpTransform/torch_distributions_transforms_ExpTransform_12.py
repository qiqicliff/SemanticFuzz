import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
shape = transform.inv(y).shape
assert shape == x.shape
assert torch.allclose(transform.inv(y), x)
assert torch.all(y > 0)
assert torch.allclose(y, torch.exp(x))
print(shape)
