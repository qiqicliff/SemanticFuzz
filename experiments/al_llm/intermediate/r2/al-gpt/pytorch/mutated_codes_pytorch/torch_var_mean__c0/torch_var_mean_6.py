import torch
torch.manual_seed(2)
input_data = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
var, mean = torch.var_mean(input_data, dim=2, correction=0, keepdim=True)
assert tuple(var.shape) == (2, 3, 1)
assert tuple(mean.shape) == (2, 3, 1)
expected_var = torch.var(input_data, dim=2, correction=0, keepdim=True)
expected_mean = torch.mean(input_data, dim=2, keepdim=True)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.dtype == input_data.dtype
assert mean.dtype == input_data.dtype
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert torch.all(var >= 0)
assert input_data.shape[2] == 8
