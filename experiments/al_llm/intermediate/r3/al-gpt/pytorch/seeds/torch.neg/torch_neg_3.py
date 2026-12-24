import torch
x = torch.tensor([], dtype=torch.float32)
y = torch.neg(x)
assert y.numel() == 0
assert y.shape == x.shape
assert y.dtype == x.dtype
z = torch.neg(torch.tensor([-8.0]))
assert torch.equal(z, torch.tensor([8.0]))
assert torch.equal(torch.neg(z), torch.tensor([-8.0]))
