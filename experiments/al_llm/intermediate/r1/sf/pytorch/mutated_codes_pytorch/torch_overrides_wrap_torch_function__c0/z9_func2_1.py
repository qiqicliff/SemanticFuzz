import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

x = torch.randn(3, 3, requires_grad=True)
y = torch.randn(3, 3, requires_grad=True)

try:
    z = wrapped_func(x, y)
except Exception:
    pass

try:
    grad_x, grad_y = torch.autograd.grad(z.sum(), [x, y], retain_graph=True)
except Exception:
    pass
