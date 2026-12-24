import torch

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2], requires_grad=True)

try:
    output_tensor = torch.neg(input_tensor)
except Exception:
    pass

try:
    grad_output = torch.autograd.grad(output_tensor.sum(), input_tensor, create_graph=True)[0]
except Exception:
    pass
