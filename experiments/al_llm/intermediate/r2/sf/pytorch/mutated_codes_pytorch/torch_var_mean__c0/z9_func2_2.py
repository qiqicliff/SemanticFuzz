import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

try:
    var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
except Exception:
    pass

torch.save((var, mean), 'temp_var_mean.pt')

try:
    loaded_var, loaded_mean = torch.load('temp_var_mean.pt')
except Exception:
    pass

try:
    var2, mean2 = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
except Exception:
    pass
