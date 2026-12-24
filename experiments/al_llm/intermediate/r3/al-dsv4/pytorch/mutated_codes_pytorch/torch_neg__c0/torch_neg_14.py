import torch

x = torch.tensor([2.0, -3.0], requires_grad=True)
y = torch.neg(x)
loss = y.sum()
loss.backward()

print(y)
print(x.grad)
