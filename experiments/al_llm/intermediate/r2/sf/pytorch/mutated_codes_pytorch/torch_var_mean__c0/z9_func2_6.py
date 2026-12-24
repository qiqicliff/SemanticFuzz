import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

try:
    input_half = input_data.half()
except Exception:
    pass

try:
    var, mean = torch.var_mean(input_half, dim=(0, 2), correction=0, keepdim=False)
except Exception:
    pass
