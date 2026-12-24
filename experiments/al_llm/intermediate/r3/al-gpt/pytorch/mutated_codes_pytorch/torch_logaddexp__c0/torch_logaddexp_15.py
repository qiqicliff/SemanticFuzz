import torch

x = torch.tensor([-1000.0, 1000.0, 0.0, -20.0])
y = torch.tensor([-1001.0, 999.0, 0.0, 20.0])
result = torch.logaddexp(x, y)

assert result.shape == x.shape
assert torch.isfinite(result).all()
assert torch.allclose(result[:2], torch.tensor([-999.6867, 1000.3133]), atol=1e-3)
assert torch.allclose(result[2], torch.tensor(0.6931472), atol=1e-6)
assert torch.allclose(result[3], torch.tensor(20.0), atol=1e-6)
assert torch.all(result >= torch.maximum(x, y))
assert torch.allclose(torch.logaddexp(y, x), result)
assert result.dtype == torch.float32
assert result.numel() == 4
assert result[0] > x[0]
assert result[1] > x[1]
assert result[2] > x[2]
assert result[3] > y[3] - 1e-6
print(result)
