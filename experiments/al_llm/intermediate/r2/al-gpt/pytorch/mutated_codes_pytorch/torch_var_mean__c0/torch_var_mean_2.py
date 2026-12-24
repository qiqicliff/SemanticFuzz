import torch
torch.manual_seed(2)
input_data = torch.randn(2, 3, 4, dtype=torch.float32)
dim = 2
correction = 1
keepdim = True
var_out = torch.empty((2, 3, 1), dtype=input_data.dtype)
mean_out = torch.empty((2, 3, 1), dtype=input_data.dtype)
result = torch.var_mean(input_data, dim=dim, correction=correction, keepdim=keepdim, out=(var_out, mean_out))
var, mean = result
reference_var = input_data.var(dim=dim, correction=correction, keepdim=keepdim)
reference_mean = input_data.mean(dim=dim, keepdim=keepdim)
print("variance:", var)
print("mean:", mean)
print("output identity:", var is var_out, mean is mean_out)
assert var is var_out
assert mean is mean_out
assert torch.allclose(var, reference_var)
assert torch.allclose(mean, reference_mean)
