import torch
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)
expected = torch.log(torch.exp(x) + torch.exp(y))
assert torch.allclose(result, expected)
assert result.shape == x.shape
assert torch.isfinite(result).all()
assert torch.all(result > torch.maximum(x, y))
assert torch.all(result < torch.maximum(x, y) + 1.0)
assert torch.logaddexp(x, y).dtype == x.dtype
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
assert torch.allclose(torch.logaddexp(x, x), x + torch.log(torch.tensor(2.0)))
assert torch.allclose(torch.logaddexp(x, y), result)
assert result.numel() == 3
assert result.device == x.device
assert torch.logaddexp(torch.tensor(0.0), torch.tensor(0.0)).item() > 0
assert torch.logaddexp(torch.tensor(-100.0), torch.tensor(-100.0)).item() < -99
assert torch.logaddexp(torch.tensor(100.0), torch.tensor(100.0)).item() > 100
assert torch.all(torch.logaddexp(x, y) >= x)
assert torch.all(torch.logaddexp(x, y) >= y)
assert not torch.equal(result, torch.logaddexp(x, y).sum())
assert result.tolist()[0] > 2.0
assert result.tolist()[2] > 4.0
