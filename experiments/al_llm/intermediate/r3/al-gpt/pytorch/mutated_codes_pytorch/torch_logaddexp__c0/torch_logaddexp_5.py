import torch

x = torch.tensor([-2.0, 0.0, 2.0])
y = torch.tensor([1.0, 0.0, -1.0])
result = torch.logaddexp(x, y)

expected = torch.log(torch.exp(x) + torch.exp(y))
assert torch.allclose(result, expected)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert torch.isfinite(result).all()
assert torch.all(result >= torch.maximum(x, y))
assert torch.all(result <= torch.maximum(x, y) + 1.0)
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
assert result[1] > 0.0
assert result[0] > y[0]
assert result[2] > x[2]
print(result)
print(result.tolist())
assert result.numel() == 3
assert not result.requires_grad
print("case 2 passed")
