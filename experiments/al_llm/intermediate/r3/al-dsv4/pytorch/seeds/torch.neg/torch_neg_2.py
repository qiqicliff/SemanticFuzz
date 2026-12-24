import torch
x = torch.tensor([0.0, -0.0, 1e-8, -1e-8])
y = torch.neg(x)
print(y)
print(y[0] == 0.0)
print(y[1] == 0.0)
print(torch.isneginf(y).any())
