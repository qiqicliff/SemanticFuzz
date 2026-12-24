import torch
x = torch.tensor([0.0, 0.5, 3.0, 8.0], dtype=torch.float64)
out = torch.empty_like(x)
returned = torch.special.i0e(x, out=out)
expected = torch.special.i0(x) * torch.exp(-torch.abs(x))
assert returned is out
torch.testing.assert_close(out, expected)
assert torch.isfinite(out).all()
print(out)
