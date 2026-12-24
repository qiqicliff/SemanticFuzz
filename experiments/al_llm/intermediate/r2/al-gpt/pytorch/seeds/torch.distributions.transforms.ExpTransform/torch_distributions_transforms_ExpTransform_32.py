import torch
from torch.distributions.transforms import ExpTransform

values = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
result = transform(values)
assert result.shape == values.shape
assert torch.allclose(result, torch.exp(values))
assert torch.all(result > 0)
print(result)
