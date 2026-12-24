import torch

x = torch.tensor([[-3.0], [0.0], [2.0]])
y = torch.tensor([[-2.0, 1.0, 4.0]])
result = torch.logaddexp(x, y)
assert result.shape == (3, 3)
assert torch.isfinite(result).all()
assert torch.all(result >= torch.maximum(x, y))
assert torch.allclose(result[0], torch.logaddexp(x[0], y[0]))
assert torch.allclose(result[1], torch.logaddexp(x[1], y[0]))
assert torch.allclose(result[2], torch.logaddexp(x[2], y[0]))
out = torch.empty_like(result)
returned = torch.logaddexp(x, y, out=out)
assert returned is out
assert torch.allclose(out, result)
assert torch.allclose(torch.logaddexp(y, x), result)
assert torch.allclose(torch.logaddexp(torch.zeros_like(result), result), result + torch.log1p(torch.exp(-result)))
assert torch.isfinite(out).all()
print(result)
