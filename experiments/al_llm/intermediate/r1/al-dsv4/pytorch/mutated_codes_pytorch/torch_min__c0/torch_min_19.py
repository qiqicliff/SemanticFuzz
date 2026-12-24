import torch

x = torch.tensor([[4.0, 2.0], [1.0, 5.0]], requires_grad=True)

r1 = torch.min(x, dim=0, keepdim=True)
r2 = torch.min(x, dim=0, keepdim=True)

print(torch.equal(r1.values, r2.values))
print(torch.equal(r1.indices, r2.indices))

r1.values.sum().backward()

print(x.grad)
print(x.grad.sum())
