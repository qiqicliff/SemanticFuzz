import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
out_tensor = torch.empty_like(L)
try:
    result1 = torch.cholesky_inverse(L)
except Exception:
    pass
try:
    torch.cholesky_inverse(L, out=out_tensor)
except Exception:
    pass
