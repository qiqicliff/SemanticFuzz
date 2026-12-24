import torch

x = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float64)
y = torch.tensor([-0.5, 1.5, 3.5], dtype=torch.float64)
out = torch.empty_like(x)
returned = torch.logaddexp(x, y, out=out)
expected = torch.log(torch.exp(x) + torch.exp(y))
assert returned is out
assert torch.allclose(out, expected)
assert torch.allclose(out, torch.logaddexp(y, x))
assert out.dtype == torch.float64
assert out.device.type == "cpu"
assert out.shape == x.shape
assert torch.isfinite(out).all()
assert torch.all(out > x)
assert torch.all(out > y)
assert torch.allclose(out[1], x[1] + torch.log(torch.tensor(2.0, dtype=x.dtype)))
print(out)
print("out parameter passed")
assert out.numel() == 3
assert out.ndim == 1
assert torch.all(out[1:] > out[:-1])
assert torch.allclose(torch.logaddexp(x, x), x + torch.log(torch.tensor(2.0, dtype=x.dtype)))
assert torch.allclose(torch.logaddexp(y, y), y + torch.log(torch.tensor(2.0, dtype=y.dtype)))
assert torch.all(out <= torch.maximum(x, y) + torch.log(torch.tensor(2.0, dtype=x.dtype)))
