import torch
torch.manual_seed(1)
input_data = torch.randn(3, 4, 5, dtype=torch.float32)
dim = 1
correction = 1
keepdim = True
var, mean = torch.var_mean(input_data, dim=dim, correction=correction, keepdim=keepdim)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == (3, 1, 5)
assert mean.shape == (3, 1, 5)
expected_var = input_data.var(dim=dim, correction=correction, keepdim=keepdim)
expected_mean = input_data.mean(dim=dim, keepdim=keepdim)
print("expected_var shape:", expected_var.shape)
print("expected_mean shape:", expected_mean.shape)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
print("test passed")
print("keepdim=True works")
print("finished")
