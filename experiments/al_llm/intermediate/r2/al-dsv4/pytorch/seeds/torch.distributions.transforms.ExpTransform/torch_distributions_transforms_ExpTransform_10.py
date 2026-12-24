import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([[[0.0], [1.0]], [[2.0], [3.0]]])
transform = ExpTransform(cache_size=2)
y = transform(x)
z = transform(x)
assert y.shape == transform.forward_shape(x.shape)
assert torch.equal(y, z)
assert torch.allclose(y, torch.exp(x))

print(y.shape)
