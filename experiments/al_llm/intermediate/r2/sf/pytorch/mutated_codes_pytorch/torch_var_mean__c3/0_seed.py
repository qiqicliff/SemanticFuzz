import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)
assert isinstance(var, torch.Tensor) and isinstance(mean, torch.Tensor)
assert var.shape == () and mean.shape == ()
assert var.dtype == torch.float32 and mean.dtype == torch.float32

var_dim0, mean_dim0 = torch.var_mean(input_data, dim=0, correction=1, keepdim=False)
assert var_dim0.shape == (4, 5) and mean_dim0.shape == (4, 5)

var_keepdim, mean_keepdim = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
assert var_keepdim.shape == (3, 1, 5) and mean_keepdim.shape == (3, 1, 5)

out_var = torch.empty_like(input_data[..., 0])
out_mean = torch.empty_like(input_data[..., 0])
torch.var_mean(input_data, dim=2, correction=0, keepdim=False, out=(out_var, out_mean))
assert out_var.shape == (3, 4) and out_mean.shape == (3, 4)