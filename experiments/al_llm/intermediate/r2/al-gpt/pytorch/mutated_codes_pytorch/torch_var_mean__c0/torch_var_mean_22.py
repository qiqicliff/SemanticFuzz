import torch
torch.manual_seed(2)
input_data = torch.randn(3, 4, 5, dtype=torch.float64)
var, mean = torch.var_mean(input_data, dim=2, correction=2, keepdim=False)
assert var.shape == (3, 4)
assert mean.shape == (3, 4)
assert var.dtype == torch.float64
assert mean.dtype == torch.float64
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
expected_mean = input_data.mean(dim=2)
expected_var = input_data.var(dim=2, correction=2)
assert torch.allclose(mean, expected_mean)
assert torch.allclose(var, expected_var)
assert (var >= 0).all()
print("program3", var.shape, mean.shape)
print(float(var.sum()))
print(float(mean.sum()))
print(input_data.dtype)
