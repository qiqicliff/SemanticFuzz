import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
assert y.shape == x.shape
assert y.numel() == 0
shape = transform.forward_shape(torch.Size([0]))
assert shape == torch.Size([0])
a = torch.tensor([0.5], dtype=torch.float32)
assert transform.forward_shape(a.shape) == a.shape
assert torch.allclose(transform(a), torch.exp(a))
