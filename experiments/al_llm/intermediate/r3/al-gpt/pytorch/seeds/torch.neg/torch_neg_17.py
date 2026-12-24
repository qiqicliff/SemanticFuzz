import torch
x = torch.tensor([[1, -2], [3, -4]])
y = torch.neg(x)
assert torch.equal(y, torch.tensor([[-1, 2], [-3, 4]]))
assert y.shape == (2, 2)
assert y.dtype == x.dtype
assert torch.equal(torch.neg(y), x)
assert x.sum().item() == -2
assert y.sum().item() == 2
