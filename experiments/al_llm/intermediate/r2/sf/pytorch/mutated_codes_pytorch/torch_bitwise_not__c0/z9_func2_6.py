import torch
import torch.fx

def func(x):
    return torch.bitwise_not(x)

try:
    traced = torch.fx.symbolic_trace(func)
except Exception:
    pass

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)

try:
    result = traced(input_tensor)
except Exception:
    pass
