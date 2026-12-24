import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)

expected = torch.log(torch.exp(x) + torch.exp(y))
assert torch.allclose(result, expected)
assert result.shape == x.shape
assert result.dtype == x.dtype
assert torch.isfinite(result).all()
assert torch.all(result > torch.maximum(x, y))
assert torch.all(result < torch.maximum(x, y) + 1.0)
print(result)
print("case 1 passed")
assert result.numel() == 3
assert result.device == x.device
assert torch.allclose(torch.logaddexp(y, x), result)
assert torch.all(result[1:] > result[:-1])
assert not result.requires_grad
print(result.tolist())
print("done")
