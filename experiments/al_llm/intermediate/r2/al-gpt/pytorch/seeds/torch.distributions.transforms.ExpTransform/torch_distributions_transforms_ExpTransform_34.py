import torch
from torch.distributions.transforms import ExpTransform

values = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
result = transform(values)
assert result.numel() == 3
assert torch.allclose(result[0], torch.tensor(2.7182817))
assert torch.allclose(result[2], torch.exp(torch.tensor(-1.0)))
assert (result > 0).all()
print(result)
