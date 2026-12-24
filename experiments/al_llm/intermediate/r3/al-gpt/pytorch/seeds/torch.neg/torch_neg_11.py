import torch
x = torch.tensor([])
y = torch.neg(x)
assert y.numel() == 0
assert y.shape == x.shape
assert y.dtype == x.dtype
assert torch.equal(y, x)
assert torch.equal(torch.neg(y), x)
assert y.device == x.device
