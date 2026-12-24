import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)
expected_var = input_data.var(dim=None, correction=1)
expected_mean = input_data.mean(dim=None)
print("var:", var)
print("mean:", mean)
print("expected_var:", expected_var)
print("expected_mean:", expected_mean)
assert var.shape == torch.Size([])
assert mean.shape == torch.Size([])
assert torch.isclose(var, expected_var)
assert torch.isclose(mean, expected_mean)
assert var.item() >= 0.0
assert mean.item() > -10.0
assert mean.item() < 10.0
assert var.numel() == 1
assert mean.numel() == 1
print("program 1 passed")
