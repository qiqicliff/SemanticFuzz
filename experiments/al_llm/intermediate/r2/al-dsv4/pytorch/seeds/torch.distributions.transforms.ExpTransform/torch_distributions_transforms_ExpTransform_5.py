import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float32)
transform = ExpTransform(cache_size=2)
y = transform(x)
ladj = transform.log_abs_det_jacobian(x, y)
assert torch.allclose(ladj, x)
assert y.shape == x.shape
print(y)
print(ladj)
print(transform.cache_size)
