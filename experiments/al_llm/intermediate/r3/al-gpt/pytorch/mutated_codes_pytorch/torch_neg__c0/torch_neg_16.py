import torch
x = torch.tensor([0.0, 2.5, -3.0])
y = torch.neg(x)
assert torch.equal(y, torch.tensor([0.0, -2.5, 3.0]))
assert torch.equal(x, torch.tensor([0.0, 2.5, -3.0]))
assert y.shape == x.shape
assert y.dtype == x.dtype
assert torch.equal(torch.neg(y), x)
assert y.device == x.device
