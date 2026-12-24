import torch
input_data = torch.arange(1.0, 13.0).reshape(3, 4)
dim = None
correction = 1
keepdim = False
var, mean = torch.var_mean(
    input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim
)
expected_mean = input_data.mean()
expected_var = input_data.var(correction=correction)
assert var.shape == torch.Size([])
assert mean.shape == torch.Size([])
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
print("variance:", var.item())
print("mean:", mean.item())
print("shape:", var.shape)
