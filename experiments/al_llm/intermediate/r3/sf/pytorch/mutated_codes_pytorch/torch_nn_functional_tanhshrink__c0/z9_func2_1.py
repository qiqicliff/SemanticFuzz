import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32, requires_grad=True)

try:
    output = F.tanhshrink(input_data)
    grad_output = torch.autograd.grad(output.sum(), input_data, retain_graph=True)[0]
except Exception:
    pass
