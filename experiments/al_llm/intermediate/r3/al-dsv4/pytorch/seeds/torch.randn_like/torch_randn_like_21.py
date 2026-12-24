import torch

x = torch.randn(2, 3, dtype=torch.float64, device="cpu")
y = torch.randn_like(x, dtype=torch.float64, layout=torch.strided, device="cpu", requires_grad=True)
z = (y * y).sum()
z.backward()
print(y.grad)
print(y.requires_grad)
print(y.shape)
print(y.dtype)
print(y.device)
print(y.layout)
