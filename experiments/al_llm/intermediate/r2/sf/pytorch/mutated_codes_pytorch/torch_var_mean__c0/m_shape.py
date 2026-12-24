import torch

input_data = torch.randn(1024, 1024, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)
assert var.ndim == 0 and mean.ndim == 0
assert var.dtype == torch.float32 and mean.dtype == torch.float32

var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
assert var.shape == (1024, 1, 1024) and mean.shape == (1024, 1, 1024)
assert var.dtype == torch.float32 and mean.dtype == torch.float32

var, mean = torch.var_mean(input_data, dim=(0, 2), correction=0, keepdim=False)
assert var.shape == (1024,) and mean.shape == (1024,)
assert var.dtype == torch.float32 and mean.dtype == torch.float32

out_var = torch.empty(1024, dtype=torch.float32)
out_mean = torch.empty(1024, dtype=torch.float32)
torch.var_mean(input_data, dim=1, correction=1, keepdim=False, out=(out_var, out_mean))
assert out_var.shape == (1024, 1024) and out_mean.shape == (1024, 1024)
assert out_var.dtype == torch.float32 and out_mean.dtype == torch.float32
