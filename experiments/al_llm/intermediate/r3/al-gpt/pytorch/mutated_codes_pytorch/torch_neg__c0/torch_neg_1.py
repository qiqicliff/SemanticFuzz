import torch
x = torch.tensor([[1, -2], [3, -4]], dtype=torch.int64)
y = torch.neg(x)
expected = torch.tensor([[-1, 2], [-3, 4]], dtype=torch.int64)
assert torch.equal(y, expected)
assert y.shape == (2, 2)
assert y.dtype == torch.int64
assert torch.equal(torch.neg(y), x)
assert torch.equal(x, torch.tensor([[1, -2], [3, -4]]))
