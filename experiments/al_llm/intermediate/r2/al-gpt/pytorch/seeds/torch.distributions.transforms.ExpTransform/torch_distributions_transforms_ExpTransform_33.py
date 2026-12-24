import torch
from torch.distributions.transforms import ExpTransform

values = torch.tensor([-2.0, 0.5, 2.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
result = transform(values)
expected = torch.exp(values)
assert torch.allclose(result, expected)
assert result.dtype == values.dtype
assert torch.isfinite(result).all()
print(result)
