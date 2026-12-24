import torch
import torch.nn as nn

torch.manual_seed(2)
linear = nn.Linear(10, 20)

returned = torch.nn.utils.spectral_norm(linear, n_power_iterations=5, eps=1e-12, dim=0, name='weight')

x = torch.randn(4, 10)
y = returned(x)

print(returned is linear)
print(returned.weight_orig.shape)
print(returned.weight.shape)
print(y.shape)
print(returned.weight_orig.requires_grad)
print(returned.weight.requires_grad)
print(returned.weight_orig.dtype)
