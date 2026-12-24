import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu", requires_grad=True)

try:
    result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    grad = torch.autograd.grad(result.sum(), input_tensor, retain_graph=True)
except Exception:
    pass
