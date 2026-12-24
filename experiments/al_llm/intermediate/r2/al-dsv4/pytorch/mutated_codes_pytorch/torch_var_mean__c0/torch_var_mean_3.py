import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var_out = torch.empty((), dtype=torch.float32)
mean_out = torch.empty((), dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False, out=(var_out, mean_out))

print("Input shape:", tuple(input_data.shape))
print("Variance shape:", tuple(var.shape))
print("Mean shape:", tuple(mean.shape))

assert var.shape == torch.Size([])
assert mean.shape == torch.Size([])
assert torch.isclose(var, input_data.var(correction=1)).all()
assert torch.isclose(mean, input_data.mean()).all()
assert torch.equal(var, var_out)
assert torch.equal(mean, mean_out)

print("Variance value:", var.item())
print("Mean value:", mean.item())
