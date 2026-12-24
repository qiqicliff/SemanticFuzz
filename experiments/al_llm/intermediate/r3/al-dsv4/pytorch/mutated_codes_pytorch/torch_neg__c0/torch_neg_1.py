import torch
a = torch.tensor([[1, -2], [3, -4]])
b = torch.neg(a)
print(b)
print(b.shape)
print(b.dtype)
c = torch.neg(b)
print(torch.equal(c, a))
