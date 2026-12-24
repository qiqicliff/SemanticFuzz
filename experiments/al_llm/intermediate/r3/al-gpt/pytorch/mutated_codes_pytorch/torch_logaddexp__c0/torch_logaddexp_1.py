import torch

x = torch.tensor([-80.0, -10.0, 0.0, 10.0, 80.0], dtype=torch.float64)
y = torch.tensor([-81.0, -11.0, 1.0, 9.0, 79.0], dtype=torch.float64)
result = torch.logaddexp(x, y)
assert result.dtype == torch.float64
assert result.device == x.device
assert result.shape == x.shape
assert torch.isfinite(result).all()
assert torch.all(result >= torch.maximum(x, y))
assert torch.all(result <= torch.maximum(x, y) + 1.0)
near_equal = torch.logaddexp(torch.tensor([5.0]), torch.tensor([5.0]))
assert torch.allclose(near_equal, torch.tensor([5.693147]), atol=1e-5)
large_gap = torch.logaddexp(torch.tensor([100.0]), torch.tensor([-100.0]))
assert torch.allclose(large_gap, torch.tensor([100.0]))
assert torch.allclose(result, torch.logaddexp(y, x))
assert torch.allclose(torch.logaddexp(x, x), x + torch.log(torch.tensor(2.0, dtype=x.dtype)))
print(result)
