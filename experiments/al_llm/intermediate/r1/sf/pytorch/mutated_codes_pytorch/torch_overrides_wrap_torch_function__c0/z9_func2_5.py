import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

x = torch.randn(3, 3)
y = torch.randn(3, 3)

try:
    out1 = wrapped_func(x, y)
except Exception:
    pass

try:
    softmax_x = torch.softmax(x, dim=-1)
    softmax_y = torch.softmax(y, dim=-1)
    out2 = wrapped_func(softmax_x, softmax_y)
except Exception:
    pass
