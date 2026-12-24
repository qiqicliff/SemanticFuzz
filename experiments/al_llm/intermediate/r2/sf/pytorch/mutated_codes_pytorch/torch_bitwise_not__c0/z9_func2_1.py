import torch
import torch.autograd

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32, requires_grad=True)

try:
    result = torch.bitwise_not(input_tensor)
except Exception:
    pass

try:
    grad = torch.autograd.grad(result.sum(), input_tensor, create_graph=True, allow_unused=True)
except Exception:
    pass
