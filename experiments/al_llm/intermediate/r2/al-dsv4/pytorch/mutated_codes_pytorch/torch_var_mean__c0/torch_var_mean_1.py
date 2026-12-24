import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=1, correction=0, keepdim=True)

print("Input shape:", tuple(input_data.shape))
print("Variance shape:", tuple(var.shape))
print("Mean shape:", tuple(mean.shape))

assert var.shape == (3, 1, 5)
assert mean.shape == (3, 1, 5)
assert torch.isclose(var, input_data.var(dim=1, correction=0, keepdim=True)).all()
assert torch.isclose(mean, input_data.mean(dim=1, keepdim=True)).all()

print("Variance values:")
print(var)
print("Mean values:")
print(mean)

print("Program 2 completed successfully")
