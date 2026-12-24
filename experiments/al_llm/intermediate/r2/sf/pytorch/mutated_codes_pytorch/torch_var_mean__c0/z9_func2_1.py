import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32, requires_grad=True)

try:
    var, mean = torch.var_mean(input_data, dim=(0, 2), correction=0, keepdim=False)
except Exception:
    pass

try:
    grad_var, grad_mean = torch.autograd.grad(var.sum() + mean.sum(), input_data, retain_graph=True)
except Exception:
    pass
