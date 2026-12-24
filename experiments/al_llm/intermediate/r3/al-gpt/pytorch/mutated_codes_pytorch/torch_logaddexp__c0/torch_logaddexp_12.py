import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)

expected = torch.log(torch.exp(x) + torch.exp(y))
assert torch.allclose(result, expected)
assert result.shape == x.shape
assert torch.isfinite(result).all()
assert torch.all(result > x)
assert torch.all(result > y)
assert torch.allclose(result, torch.logaddexp(y, x))
assert result.dtype == x.dtype
assert result.device == x.device
assert result.numel() == 3
assert result[0] < result[1] < result[2]
assert torch.allclose(result - y, torch.log1p(torch.exp(x - y)))
print(result)
