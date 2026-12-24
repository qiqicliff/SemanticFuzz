import torch
input_data = torch.tensor([[1.0, 2.0, 3.0],
                           [4.0, 5.0, 6.0]])
dim = 0
correction = 0
keepdim = False
var, mean = torch.var_mean(
    input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim
)
expected_var = input_data.var(dim=dim, correction=correction)
expected_mean = input_data.mean(dim=dim)
assert var.shape == (3,)
assert mean.shape == (3,)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
print(var)
print(mean)
print("shape:", var.shape)
