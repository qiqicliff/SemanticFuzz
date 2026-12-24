import torch
x = torch.tensor([-10.0, -2.0, 0.0, 2.0, 10.0], dtype=torch.float64)
y = torch.special.i0e(x)
expected = torch.special.i0(x) * torch.exp(-torch.abs(x))
torch.testing.assert_close(y, expected)
assert torch.allclose(y, y.flip(0))
assert torch.all(y > 0)
print(y)
