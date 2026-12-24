import torch

x = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
y = torch.tensor([[1.0, 0.0], [3.0, 2.0]])
result = torch.logaddexp(x, y)

expected = torch.log(torch.exp(x) + torch.exp(y))
assert torch.allclose(result, expected)
assert result.shape == (2, 2)
assert result.dtype == x.dtype
assert torch.isfinite(result).all()
assert torch.all(result >= torch.maximum(x, y))
assert torch.all(result <= torch.maximum(x, y) + 1.0)
assert torch.allclose(result, result.transpose(0, 1))
assert torch.allclose(torch.logaddexp(y, x), result)
assert result[0, 0] == result[0, 1]
assert result[1, 0] == result[1, 1]
assert result[1, 0] > result[0, 0]
print(result)
print(result.tolist())
assert result.numel() == 4
assert result.device == x.device
print("case 3 passed")
