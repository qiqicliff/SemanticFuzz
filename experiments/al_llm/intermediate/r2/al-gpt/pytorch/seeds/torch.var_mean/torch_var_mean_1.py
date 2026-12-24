import torch
torch.manual_seed(1)
input_data = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
dim = 0
correction = 0
keepdim = True
var, mean = torch.var_mean(input_data, dim=dim, correction=correction, keepdim=keepdim)
manual_mean = input_data.mean(dim=dim, keepdim=keepdim)
manual_var = ((input_data - manual_mean) ** 2).mean(dim=dim, keepdim=keepdim)
print("input:", input_data)
print("variance:", var)
print("mean:", mean)
print("variance shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == (1, 3, 4)
assert mean.shape == (1, 3, 4)
assert torch.allclose(var, manual_var)
assert torch.allclose(mean, manual_mean)
