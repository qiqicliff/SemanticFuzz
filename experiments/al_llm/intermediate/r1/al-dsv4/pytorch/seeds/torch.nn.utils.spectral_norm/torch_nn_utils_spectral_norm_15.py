import torch
import torch.nn as nn

torch.manual_seed(4)
conv_t = nn.ConvTranspose2d(4, 8, 3)

torch.nn.utils.spectral_norm(conv_t, n_power_iterations=3, eps=1e-12, dim=1, name='weight')

x = torch.randn(2, 4, 6, 6)
y = conv_t(x)

print(conv_t.weight_orig.shape)
print(conv_t.weight.shape)
print(y.shape)
print(conv_t.weight_orig.requires_grad)
print(conv_t.weight.requires_grad)
print(conv_t.weight_orig.dtype)
print(conv_t.weight.dtype)
