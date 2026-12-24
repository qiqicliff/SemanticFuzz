import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
input_half = input_tensor.half()

try:
    result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    result_half = torch.randn_like(input_half, dtype=torch.float16, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass
