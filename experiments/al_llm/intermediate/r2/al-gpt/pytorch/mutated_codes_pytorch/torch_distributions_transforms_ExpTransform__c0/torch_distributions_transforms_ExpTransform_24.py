import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
expected = torch.exp(x)
assert torch.allclose(y, expected)
assert y.shape == x.shape
assert torch.all(y > 0)
recovered = transform.inv(y)
assert torch.allclose(recovered, x)
assert y.dtype == x.dtype
