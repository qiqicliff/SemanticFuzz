import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

out_var = torch.empty(4, dtype=torch.float32)
out_mean = torch.empty(4, dtype=torch.float32)

try:
    var1, mean1 = torch.var_mean(input_data, dim=1, correction=1, keepdim=False)
except Exception:
    pass

try:
    torch.var_mean(input_data, dim=1, correction=1, keepdim=False, out=(out_var, out_mean))
except Exception:
    pass
