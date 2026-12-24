import torch

x = torch.linspace(-3.0, 3.0, 5, requires_grad=True)
y = torch.special.i0e(x)
y.sum().backward()
print("x:", x)
print("y:", y)
print("grad:", x.grad)
print("Shape:", y.shape)
print("Requires grad:", x.requires_grad)
print("Done")
