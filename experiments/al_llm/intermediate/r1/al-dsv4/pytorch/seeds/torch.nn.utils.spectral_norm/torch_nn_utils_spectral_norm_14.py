import torch
import torch.nn as nn

torch.manual_seed(3)
conv = nn.Conv2d(3, 6, 3, padding=1)

torch.nn.utils.spectral_norm(conv, n_power_iterations=2, eps=1e-8, dim=0, name='weight')

x = torch.randn(2, 3, 8, 8)
y = conv(x)
loss = y.sum()
loss.backward()

print(conv.weight_orig.shape)
print(conv.weight.shape)
print(conv.weight_orig.grad is not None)
print(conv.bias.grad is not None)
print(conv.weight_orig.requires_grad)
