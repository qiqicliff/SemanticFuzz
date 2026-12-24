import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor(1.5)
transform = ExpTransform(cache_size=1)
y = transform(x)

assert y.shape == transform.forward_shape(())
assert y.shape == ()
assert torch.allclose(y, torch.exp(x))

print(y.item())
