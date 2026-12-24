import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")

x = torch.randn(3, 3)
y = torch.randn(3, 3)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        result = wrapped_func(x, y)
except Exception:
    pass
