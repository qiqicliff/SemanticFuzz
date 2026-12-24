import torch

x = torch.tensor([0.5, 1.5, 2.5])
y = torch.tensor([0.5, 2.5, 1.5])
out = torch.empty_like(x)
result = torch.logaddexp(x, y, out=out)

expected = torch.log(torch.exp(x) + torch.exp(y))
assert result is out
assert torch.allclose(out, expected)
assert out.shape == x.shape
assert out.dtype == x.dtype
assert torch.isfinite(out).all()
assert torch.all(out >= torch.maximum(x, y))
assert torch.all(out <= torch.maximum(x, y) + 1.0)
assert torch.allclose(torch.logaddexp(y, x), out)
assert out[0] > x[0]
assert out[1] > y[1]
assert out[2] > x[2]
assert out.numel() == 3
print(out)
print(out.tolist())
assert not out.requires_grad
assert out.device == x.device
print("case 4 passed")
