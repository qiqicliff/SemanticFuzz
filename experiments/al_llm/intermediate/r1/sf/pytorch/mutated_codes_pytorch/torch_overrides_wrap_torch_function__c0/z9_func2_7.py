import torch
import torch.fx

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

def model(x, y):
    return wrapped_func(x, y)

x = torch.randn(3, 3)
y = torch.randn(3, 3)

try:
    traced = torch.fx.symbolic_trace(model)
except Exception:
    pass

try:
    result = traced(x, y)
except Exception:
    pass
