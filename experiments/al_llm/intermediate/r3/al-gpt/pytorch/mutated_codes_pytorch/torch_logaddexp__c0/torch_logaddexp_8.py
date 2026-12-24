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
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
shift = 7.0
shifted = torch.logaddexp(x + shift, y + shift)
assert torch.allclose(shifted, result + shift)
assert torch.allclose(torch.logaddexp(x, x), x + torch.log(torch.tensor(2.0)))
assert result.dtype == x.dtype
assert result.device == x.device
assert result.numel() == 3
assert torch.all(result[1:] > result[:-1])
print(result)
