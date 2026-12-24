import torch
input_data = torch.arange(24.0).reshape(2, 3, 4)
dim = 1
correction = 1
keepdim = True
var, mean = torch.var_mean(
    input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim
)
expected_var = input_data.var(dim=dim, correction=correction, keepdim=True)
expected_mean = input_data.mean(dim=dim, keepdim=True)
assert var.shape == (2, 1, 4)
assert mean.shape == (2, 1, 4)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
print("variance shape:", var.shape)
print("mean shape:", mean.shape)
print(var)
print(mean)
