import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        var, mean = torch.var_mean(input_data, dim=0, correction=1, keepdim=False)
except Exception:
    pass
