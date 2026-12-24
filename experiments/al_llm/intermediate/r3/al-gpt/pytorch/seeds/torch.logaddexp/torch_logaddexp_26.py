import torch

x = torch.tensor([-1000.0, -5.0, 0.0, 5.0, 1000.0])
y = torch.tensor([-999.0, -4.0, 0.0, 4.0, 999.0])
result = torch.logaddexp(x, y)
assert result.shape == x.shape
assert torch.isfinite(result).all()
assert torch.allclose(result, torch.logaddexp(y, x))
assert torch.all(result >= torch.maximum(x, y))
assert result[0] > y[0]
assert result[-1] > x[-1]
assert torch.allclose(result[2], torch.tensor(torch.log(torch.tensor(2.0))))
delta = result - torch.maximum(x, y)
assert torch.all(delta >= 0)
assert torch.all(delta <= torch.log(torch.tensor(2.0)))
assert torch.allclose(result[1], torch.tensor(-4.0) + torch.log(torch.tensor(1.0 + torch.exp(torch.tensor(-1.0)))))
assert torch.allclose(result[3], torch.tensor(5.0) + torch.log(torch.tensor(1.0 + torch.exp(torch.tensor(-1.0)))))
assert result.dtype == torch.float32
print(result)
