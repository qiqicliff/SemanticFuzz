import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=2, correction=1, keepdim=True)

print("input shape:", tuple(input_data.shape))

print("var shape:", tuple(var.shape))
print("mean shape:", tuple(mean.shape))

expected_var = input_data.var(dim=2, correction=1, keepdim=True)
expected_mean = input_data.mean(dim=2, keepdim=True)

assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.shape == (3, 4, 1)
assert mean.shape == (3, 4, 1)


print("Keepdim reduction passed")
