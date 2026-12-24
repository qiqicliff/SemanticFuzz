import torch
from torch.distributions.transforms import ExpTransform

torch.manual_seed(0)
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        y = transform(x)
except Exception:
    pass
