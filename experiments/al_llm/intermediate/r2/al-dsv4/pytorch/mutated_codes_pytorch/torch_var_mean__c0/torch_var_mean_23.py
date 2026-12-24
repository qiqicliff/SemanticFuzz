import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

var, mean = torch.var_mean(input_data, dim=0, correction=1, keepdim=True)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == torch.Size([1, 4, 5])
assert mean.shape == torch.Size([1, 4, 5])

expected_mean = input_data.mean(dim=0, keepdim=True)
expected_var = input_data.var(dim=0, unbiased=True, keepdim=True)
print("expected mean shape:", expected_mean.shape)
print("expected var shape:", expected_var.shape)
assert torch.allclose(mean, expected_mean)
assert torch.allclose(var, expected_var)
print("var sample:", var[:, 0, :])
print("mean sample:", mean[:, 0, :])

print("done")
