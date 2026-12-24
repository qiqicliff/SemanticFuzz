import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
out_tensor = torch.empty_like(input_tensor)

try:
    result1 = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False, out=out_tensor)
except Exception:
    pass
