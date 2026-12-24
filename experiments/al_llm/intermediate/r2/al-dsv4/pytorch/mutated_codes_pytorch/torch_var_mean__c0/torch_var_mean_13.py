import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=1, correction=0, keepdim=True)
expected_var = input_data.var(dim=1, correction=0, keepdim=True)
expected_mean = input_data.mean(dim=1, keepdim=True)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == (3, 1, 5)
assert mean.shape == (3, 1, 5)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.shape == expected_var.shape
assert mean.shape == expected_mean.shape
assert var.dtype == torch.float32
assert mean.dtype == torch.float32
assert var.min() >= 0.0
assert var.max() >= 0.0
print("var sample:", var[0, 0, 0])
print("program 2 passed")
