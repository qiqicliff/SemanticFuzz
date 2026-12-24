import torch

x = torch.tensor([-3.0, 0.0, 5.0])
y = torch.tensor([2.0, 0.0, -1.0])
out = torch.empty_like(x)
returned = torch.logaddexp(x, y, out=out)

expected = torch.logaddexp(x, y)
assert returned is out
assert torch.allclose(out, expected)
assert out.shape == x.shape
assert out.dtype == x.dtype
assert torch.isfinite(out).all()
assert torch.all(out >= torch.maximum(x, y))
assert torch.allclose(torch.logaddexp(y, x), out)
assert torch.allclose(out[1], torch.tensor(torch.log(torch.tensor(2.0))))
assert out[0] > y[0]
assert out[2] > x[2]
assert out.numel() == 3
print(out)
