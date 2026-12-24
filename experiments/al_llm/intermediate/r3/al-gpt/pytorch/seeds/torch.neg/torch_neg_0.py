import torch
x = torch.tensor([0.0, 2.0, -3.0])
y = torch.neg(x)
assert torch.equal(y, torch.tensor([0.0, -2.0, 3.0]))
assert torch.equal(x, torch.tensor([0.0, 2.0, -3.0]))
assert y.shape == x.shape
assert y.dtype == x.dtype
assert y.device == x.device
assert torch.equal(torch.neg(y), x)
