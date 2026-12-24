import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32, requires_grad=True)

try:
    output = F.softmax(input_data, dim=1)
except Exception:
    pass

try:
    grad_output = torch.autograd.grad(output.sum(), input_data, retain_graph=True)[0]
except Exception:
    pass
