import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

try:
    softmax_out = torch.softmax(input_data, dim=2)
except Exception:
    pass

try:
    var, mean = torch.var_mean(softmax_out, dim=1, correction=1, keepdim=True)
except Exception:
    pass
