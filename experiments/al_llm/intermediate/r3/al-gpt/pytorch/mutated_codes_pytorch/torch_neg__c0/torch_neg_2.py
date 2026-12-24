import torch
x = torch.tensor([1.25, -2.5, 0.75], dtype=torch.float64)
y = torch.neg(x)
expected = torch.tensor([-1.25, 2.5, -0.75], dtype=torch.float64)
assert torch.allclose(y, expected)
assert y.dtype == torch.float64
assert y.numel() == 3
assert torch.allclose(torch.neg(y), x)
assert torch.allclose(x + y, torch.zeros_like(x))
