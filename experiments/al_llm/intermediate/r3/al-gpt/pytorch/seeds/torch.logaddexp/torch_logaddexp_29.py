import torch

x = torch.tensor([-10.0, -1.0, 0.0, 1.0, 10.0])
y = torch.tensor([10.0, 1.0, 0.0, -1.0, -10.0])
result = torch.logaddexp(x, y)
expected = torch.log(torch.exp(x) + torch.exp(y))
stable_expected = torch.maximum(x, y) + torch.log1p(torch.exp(-torch.abs(x - y)))
assert torch.allclose(result, stable_expected)
assert torch.allclose(result, expected, atol=1e-5)
assert result.shape == (5,)
assert torch.isfinite(result).all()
assert torch.all(result >= torch.maximum(x, y))
assert torch.all(result <= torch.maximum(x, y) + torch.log(torch.tensor(2.0)))
assert torch.allclose(result, torch.flip(result, dims=[0]))
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
assert result[2] == torch.log(torch.tensor(2.0))
assert result[0] > 10.0
assert result[-1] > 10.0
print(result)
print("symmetric inputs passed")
assert result.dtype == torch.float32
assert result.device.type == "cpu"
assert result.numel() == x.numel()
assert torch.all(result > 0)
