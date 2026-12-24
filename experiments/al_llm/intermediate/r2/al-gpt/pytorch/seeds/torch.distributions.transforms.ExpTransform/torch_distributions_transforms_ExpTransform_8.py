import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert y.shape == x.shape
assert torch.allclose(y, torch.exp(x))
assert torch.all(y > 0)
shape = transform.forward_shape(x.shape)
assert shape == x.shape
z = torch.tensor([0.0, 3.0], dtype=torch.float32)
assert transform.forward_shape(z.shape) == z.shape
