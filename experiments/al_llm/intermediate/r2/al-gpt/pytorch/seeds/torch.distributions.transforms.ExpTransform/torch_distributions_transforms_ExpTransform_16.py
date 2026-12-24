import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
inverse = transform.inv
assert inverse.inv is transform
y = transform(x)
z = inverse(y)
assert torch.allclose(z, x)
assert torch.allclose(y, torch.exp(x))
assert inverse.domain == transform.codomain
assert inverse.codomain == transform.domain
