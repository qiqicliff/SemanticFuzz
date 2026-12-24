import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=1, correction=0, keepdim=False)

print("input shape:", tuple(input_data.shape))

print("var shape:", tuple(var.shape))
print("mean shape:", tuple(mean.shape))

expected_var = input_data.var(dim=1, correction=0)
expected_mean = input_data.mean(dim=1)

assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.shape == (3, 5)
assert mean.shape == (3, 5)


print("Dim reduction with keepdim=False passed")
