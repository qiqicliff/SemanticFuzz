import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        L_bf16 = L.to(torch.bfloat16)
        result = torch.cholesky_inverse(L_bf16)
except Exception:
    pass
