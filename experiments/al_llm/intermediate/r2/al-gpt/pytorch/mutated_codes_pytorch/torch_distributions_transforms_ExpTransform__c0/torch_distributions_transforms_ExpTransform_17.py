import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
inverse = transform.inv
assert inverse.inv is transform
y = transform(x)
recovered = inverse(y)
assert torch.allclose(recovered, x)
assert torch.all(y > 0)
assert torch.allclose(y, torch.exp(x))
assert inverse.inv.inv is inverse
