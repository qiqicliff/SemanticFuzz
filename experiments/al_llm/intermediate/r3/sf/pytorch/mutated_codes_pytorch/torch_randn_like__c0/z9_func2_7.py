import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")

try:
    result1 = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    cloned = torch.clone(input_tensor)
    result2 = torch.randn_like(cloned, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass
