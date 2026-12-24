import torch
x = torch.tensor([True, False, True])
y = torch.neg(x)
assert torch.equal(y, torch.tensor([-1, 0, -1]))
assert y.dtype == torch.int64
assert y.shape == x.shape
assert torch.equal(torch.neg(y), torch.tensor([1, 0, 1]))
assert y[0].item() == -1
assert y[1].item() == 0
