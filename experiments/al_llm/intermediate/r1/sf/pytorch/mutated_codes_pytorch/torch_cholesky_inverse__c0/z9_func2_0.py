import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32, requires_grad=True)
try:
    result = torch.cholesky_inverse(L)
except Exception:
    pass
try:
    torch.autograd.backward(result, torch.ones_like(result))
except Exception:
    pass
