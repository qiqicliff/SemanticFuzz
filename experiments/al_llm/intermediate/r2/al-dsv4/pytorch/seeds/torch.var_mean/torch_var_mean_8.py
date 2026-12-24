import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)

print("input shape:", tuple(input_data.shape))

print("var:", var.item())
print("mean:", mean.item())
print("var shape:", tuple(var.shape))
print("mean shape:", tuple(mean.shape))

expected_var = input_data.var()
expected_mean = input_data.mean()

assert torch.isclose(var, expected_var).item()
assert torch.isclose(mean, expected_mean).item()
assert var.shape == torch.Size([])
assert mean.shape == torch.Size([])
print("Global reduction with keepdim=False passed")
