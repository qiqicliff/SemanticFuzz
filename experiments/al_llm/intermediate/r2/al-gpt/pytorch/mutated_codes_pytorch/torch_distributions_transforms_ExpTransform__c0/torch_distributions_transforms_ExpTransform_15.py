import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([0.5, -0.5, 1.5], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
restored = transform.inv(y)
assert restored.shape == y.shape
assert restored.numel() == x.numel()
assert torch.allclose(restored, x)
assert torch.all(y > 0)
print(restored.shape)
