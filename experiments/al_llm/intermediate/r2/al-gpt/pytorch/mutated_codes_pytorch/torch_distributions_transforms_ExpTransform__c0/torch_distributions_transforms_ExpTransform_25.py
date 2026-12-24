import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
transform = ExpTransform(cache_size=0)
y = transform(x)
expected = torch.exp(x)
assert torch.allclose(y, expected)
assert y.shape == x.shape
assert torch.all(y > 0)
recovered = transform.inv(y)
assert torch.allclose(recovered, x)
assert torch.isfinite(y).all()
