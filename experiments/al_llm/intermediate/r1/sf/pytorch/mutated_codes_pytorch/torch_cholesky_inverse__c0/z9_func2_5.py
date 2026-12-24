import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
try:
    result = torch.cholesky_inverse(L)
    result_t = torch.transpose(result, 0, 1)
except Exception:
    pass
