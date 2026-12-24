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
assert torch.all(result < torch.maximum(x, y) + 1.0)
print(result)
print(result.dtype)
print(result.device)
assert result.numel() == 3
assert result.ndim == 1
assert torch.allclose(torch.logaddexp(y, x), result)
assert torch.allclose(torch.logaddexp(x, x), x + torch.log(torch.tensor(2.0)))
assert torch.allclose(torch.logaddexp(y, y), y + torch.log(torch.tensor(2.0)))
assert torch.all(result[1:] > result[:-1])
assert result.tolist() == sorted(result.tolist())
print("basic checks passed")
