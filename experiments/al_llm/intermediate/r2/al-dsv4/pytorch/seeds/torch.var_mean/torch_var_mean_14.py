import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var_out = torch.empty(3, 4, dtype=torch.float32)
mean_out = torch.empty(3, 4, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=2, correction=2, keepdim=False, out=(var_out, mean_out))
expected_var = input_data.var(dim=2, correction=2)
expected_mean = input_data.mean(dim=2)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var_out is var
assert mean_out is mean
assert var.shape == (3, 4)
assert mean.shape == (3, 4)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert torch.allclose(var_out, expected_var)
assert torch.allclose(mean_out, expected_mean)
print("mean sample:", mean[0, 0])
print("program 3 passed")
