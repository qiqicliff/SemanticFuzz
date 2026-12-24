import torch
t = torch.arange(6).reshape(2, 3).float()
r = torch.neg(t)
print(r)
print(r.sum())
print(r.min())
print(r.max())
print(torch.neg(r).equal(t))
