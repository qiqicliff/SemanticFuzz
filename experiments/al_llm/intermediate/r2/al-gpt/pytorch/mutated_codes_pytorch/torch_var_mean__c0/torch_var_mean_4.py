import torch
torch.manual_seed(0)
input_data = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
var, mean = torch.var_mean(input_data, dim=1, correction=0, keepdim=True)
assert tuple(var.shape) == (3, 1, 5)
assert tuple(mean.shape) == (3, 1, 5)
expected_var = torch.var(input_data, dim=1, correction=0, keepdim=True)
expected_mean = torch.mean(input_data, dim=1, keepdim=True)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.dtype == input_data.dtype
assert mean.dtype == input_data.dtype
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert torch.all(var >= 0)
assert tuple(input_data.shape) == (3, 4, 5)
