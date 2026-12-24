import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.0, 1.0], [-1.0, 2.0]], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
expected = torch.exp(x)
assert torch.allclose(y, expected)
assert y.shape == (2, 2)
assert torch.all(y > 0)
recovered = transform.inv(y)
assert torch.allclose(recovered, x)
assert torch.isfinite(y).all()
