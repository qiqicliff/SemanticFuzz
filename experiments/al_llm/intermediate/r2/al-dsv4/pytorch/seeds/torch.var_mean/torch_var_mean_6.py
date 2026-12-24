import torch
torch.manual_seed(2)
input_data = torch.randn(3, 4, 5, dtype=torch.float32)
dim = 2
correction = 0
keepdim = False
var, mean = torch.var_mean(input_data, dim=dim, correction=correction, keepdim=keepdim)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == (3, 4)
assert mean.shape == (3, 4)
expected_var = input_data.var(dim=dim, correction=correction)
expected_mean = input_data.mean(dim=dim)
print("expected_var:", expected_var)
print("expected_mean:", expected_mean)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
print("test passed")
print("correction=0 works")
print("finished")
