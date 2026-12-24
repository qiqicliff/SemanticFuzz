import torch
import torch.fx

def func(x):
    return torch.var_mean(x, dim=1, correction=1, keepdim=True)

try:
    traced = torch.fx.symbolic_trace(func)
except Exception:
    pass

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

try:
    result = traced(input_data)
except Exception:
    pass
