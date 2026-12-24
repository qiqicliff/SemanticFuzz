import torch
import torch.fx

def func(x):
    return torch.special.i0e(x)

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])

try:
    traced = torch.fx.symbolic_trace(func)
except Exception:
    pass

try:
    result = traced(input_data)
except Exception:
    pass
