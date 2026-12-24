import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)

var, mean = torch.var_mean(input_data, dim=2, correction=2, keepdim=False)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == torch.Size([3, 4])
assert mean.shape == torch.Size([3, 4])

expected_mean = input_data.mean(dim=2)
expected_var = ((input_data - input_data.mean(dim=2, keepdim=True)).pow(2).sum(dim=2)) / (input_data.shape[2] - 2)
print("expected mean shape:", expected_mean.shape)
print("expected var shape:", expected_var.shape)
assert torch.allclose(mean, expected_mean)
assert torch.allclose(var, expected_var)
print("var sample:", var[0, :])
print("mean sample:", mean[0, :])

print("done")
