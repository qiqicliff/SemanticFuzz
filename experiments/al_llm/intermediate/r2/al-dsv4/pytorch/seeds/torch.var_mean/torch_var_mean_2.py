import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=2, correction=2, keepdim=False)

print("Input shape:", tuple(input_data.shape))
print("Variance shape:", tuple(var.shape))
print("Mean shape:", tuple(mean.shape))

assert var.shape == (3, 4)
assert mean.shape == (3, 4)
assert torch.isclose(var, input_data.var(dim=2, correction=2)).all()
assert torch.isclose(mean, input_data.mean(dim=2)).all()

print("Variance values:")
print(var)
print("Mean values:")
print(mean)

print("Program 3 completed successfully")
