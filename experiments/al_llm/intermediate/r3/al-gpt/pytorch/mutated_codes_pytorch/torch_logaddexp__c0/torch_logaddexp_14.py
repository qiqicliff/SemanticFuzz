import torch

x = torch.tensor([[1.0], [2.0], [3.0]])
y = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
result = torch.logaddexp(x, y)

expected = torch.log(torch.exp(x) + torch.exp(y))
assert result.shape == (3, 4)
assert torch.allclose(result, expected)
assert torch.isfinite(result).all()
assert torch.all(result >= x)
assert torch.all(result >= y)
assert torch.allclose(result[:, 0], torch.logaddexp(x[:, 0], y[0, 0]))
assert torch.allclose(result[0, :], torch.logaddexp(x[0, 0], y[0, :]))
assert torch.all(result[1:, :] > result[:-1, :])
assert torch.all(result[:, 1:] > result[:, :-1])
assert result.dtype == torch.float32
assert result.device == x.device
assert result.numel() == 12
print(result)
