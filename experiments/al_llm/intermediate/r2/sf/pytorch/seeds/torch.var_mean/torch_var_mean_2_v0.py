import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)
assert var.shape == () and mean.shape == ()
assert var.dtype == torch.float32 and mean.dtype == torch.float32

var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=False)
assert var.shape == (3, 5) and mean.shape == (3, 5)

var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
assert var.shape == (3, 1, 5) and mean.shape == (3, 1, 5)

var, mean = torch.var_mean(input_data, dim=(0, 2), correction=1, keepdim=False)
assert var.shape == (4,) and mean.shape == (4,)

var, mean = torch.var_mean(input_data, dim=(0, 2), correction=1, keepdim=True)
assert var.shape == (1, 4, 1) and mean.shape == (1, 4, 1)

out_var = torch.empty(0, dtype=torch.float32)
out_mean = torch.empty(0, dtype=torch.float32)
torch.var_mean(input_data, dim=1, correction=1, keepdim=False, out=(out_var, out_mean))
assert out_var.shape == (3, 5) and out_mean.shape == (3, 5)
assert out_var.dtype == torch.float32 and out_mean.dtype == torch.float32