import torch

input_tensor = torch.complex(torch.randn(3, 4, requires_grad=True), torch.randn(3, 4, requires_grad=True))

try:
    output_tensor = torch.view_as_real(input_tensor)
except Exception:
    pass

try:
    grad_output = torch.autograd.grad(output_tensor.sum(), input_tensor, retain_graph=True)[0]
except Exception:
    pass
