import torch
torch.manual_seed(0)
input_data = torch.randn(3, 4, 5, dtype=torch.float32)
dim = 1
correction = 1
keepdim = False
var, mean = torch.var_mean(input_data, dim=dim, correction=correction, keepdim=keepdim)
expected_var = input_data.var(dim=dim, correction=correction, keepdim=keepdim)
expected_mean = input_data.mean(dim=dim, keepdim=keepdim)
print("variance shape:", var.shape)
print("mean shape:", mean.shape)
print("variance:", var)
print("mean:", mean)
assert var.shape == (3, 5)
assert mean.shape == (3, 5)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
