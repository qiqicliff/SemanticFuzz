import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-0.5, 0.5, 1.5], dtype=torch.float32)
transform = ExpTransform(cache_size=2)
y = transform(x)
expected = torch.tensor([torch.exp(v) for v in x])
assert torch.allclose(y, expected)
assert y.numel() == 3
assert torch.all(y > 0)
recovered = transform.inv(y)
assert torch.allclose(recovered, x)
assert y.dtype == torch.float32
