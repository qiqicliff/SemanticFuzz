import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y1 = transform(x)
y2 = transform(x)
assert torch.equal(y1, y2)
assert torch.allclose(y1, torch.exp(x))
print(y1)
print(y2)
print(transform(x))
