import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=0, correction=1, keepdim=True)
expected_var = input_data.var(dim=0, correction=1, keepdim=True)
expected_mean = input_data.mean(dim=0, keepdim=True)
print("var shape:", var.shape)
print("mean shape:", mean.shape)
assert var.shape == (1, 4, 5)
assert mean.shape == (1, 4, 5)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.numel() == 20
assert mean.numel() == 20
for i in range(4):
    for j in range(5):
        assert torch.isclose(var[0, i, j], expected_var[0, i, j])
        assert torch.isclose(mean[0, i, j], expected_mean[0, i, j])
print("var sample:", var[0, 0, 0])
print("program 4 passed")
