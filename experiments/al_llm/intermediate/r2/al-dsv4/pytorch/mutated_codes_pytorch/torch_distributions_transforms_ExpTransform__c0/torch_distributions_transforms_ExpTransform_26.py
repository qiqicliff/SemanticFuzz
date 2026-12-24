import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
transform = ExpTransform(cache_size=0)
y = transform(x)
assert y.shape == x.shape
inv = transform.inv(y)
assert torch.allclose(inv, x)
print(y)
print(inv)
print(transform.inverse_shape(y.shape))
