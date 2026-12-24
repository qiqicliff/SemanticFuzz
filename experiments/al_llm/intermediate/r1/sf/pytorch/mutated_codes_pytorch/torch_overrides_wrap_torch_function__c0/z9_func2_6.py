import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

x = torch.randn(3, 3)
y = torch.randn(3, 3)
z = torch.zeros_like(x)

try:
    out1 = wrapped_func(x, y)
except Exception:
    pass

try:
    out2 = torch.add(x, y, out=z)
except Exception:
    pass
