import torch
torch.manual_seed(3)
input_data = torch.tensor([[1.0, 2.0, 4.0], [3.0, 5.0, 7.0]])
correction = 0
keepdim = False
var, mean = torch.var_mean(input_data, dim=None, correction=correction, keepdim=keepdim)
flattened = input_data.reshape(-1)
manual_mean = flattened.mean()
manual_var = ((flattened - manual_mean) ** 2).mean()
print("input:", input_data)
print("global variance:", var)
print("global mean:", mean)
print("variance dtype:", var.dtype)
print("mean dtype:", mean.dtype)
assert var.ndim == 0
assert mean.ndim == 0
assert torch.allclose(var, manual_var)
assert torch.allclose(mean, manual_mean)
