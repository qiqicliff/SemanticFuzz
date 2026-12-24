import torch

x = torch.tensor([[0.0], [1.0], [2.0]])
y = torch.tensor([[2.0, 3.0, 4.0]])
result = torch.logaddexp(x, y)
expected = torch.log(torch.exp(x) + torch.exp(y))
assert result.shape == (3, 3)
assert torch.allclose(result, expected)
assert torch.isfinite(result).all()
assert torch.all(result > x)
assert torch.all(result > y)
assert torch.allclose(result[0], torch.logaddexp(x[0], y[0]))
assert torch.allclose(result[1], torch.logaddexp(x[1], y[0]))
assert torch.allclose(result[2], torch.logaddexp(x[2], y[0]))
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
assert result.dtype == x.dtype
assert result.device == x.device
assert result.ndim == 2
assert result.numel() == 9
print(result)
print(result.shape)
assert torch.all(result[:, 1:] > result[:, :-1])
assert torch.all(result[1:, :] > result[:-1, :])
assert torch.allclose(torch.logaddexp(x, x), x + torch.log(torch.tensor(2.0)))
assert torch.allclose(torch.logaddexp(y, y), y + torch.log(torch.tensor(2.0)))
