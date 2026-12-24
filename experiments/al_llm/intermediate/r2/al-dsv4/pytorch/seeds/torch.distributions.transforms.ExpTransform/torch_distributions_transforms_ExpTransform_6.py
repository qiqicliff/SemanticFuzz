import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32, requires_grad=True)
transform = ExpTransform(cache_size=0)
y = transform(x)
y.sum().backward()
assert x.grad is not None
assert torch.allclose(x.grad, torch.exp(x))
assert y.shape == x.shape
print(y)
print(x.grad)
