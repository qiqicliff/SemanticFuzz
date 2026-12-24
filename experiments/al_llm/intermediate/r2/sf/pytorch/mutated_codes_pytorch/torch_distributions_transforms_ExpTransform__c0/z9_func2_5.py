import torch
from torch.distributions.transforms import ExpTransform

torch.manual_seed(0)
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)

try:
    x_half = x.half()
    y = transform(x_half)
except Exception:
    pass
