import torch
x = torch.tensor([1.5, -2.25, 0.5], dtype=torch.float64)
y = torch.neg(x)
expected = torch.tensor([-1.5, 2.25, -0.5], dtype=torch.float64)
assert torch.allclose(y, expected)
assert y.dtype == torch.float64
assert y.shape == x.shape
assert torch.allclose(torch.neg(y), x)
assert torch.equal(x, torch.tensor([1.5, -2.25, 0.5], dtype=torch.float64))
assert y.device == x.device
