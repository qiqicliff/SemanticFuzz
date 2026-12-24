import torch
from torch.distributions.transforms import ExpTransform

torch.manual_seed(0)
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32, requires_grad=True)
transform = ExpTransform(cache_size=1)

try:
    y = transform(x)
    grads = torch.autograd.grad(y.sum(), x, retain_graph=True)
except Exception:
    pass
