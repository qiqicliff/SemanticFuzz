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
scalar = torch.tensor(0.0)
scalar_result = torch.logaddexp(scalar, scalar)
assert torch.allclose(scalar_result, torch.tensor(torch.log(torch.tensor(2.0))))
assert scalar_result.ndim == 0
a = torch.tensor([-2.0, 0.0, 2.0])
b = torch.tensor([2.0, 0.0, -2.0])
symmetric = torch.logaddexp(a, b)
assert torch.allclose(symmetric, torch.logaddexp(b, a))
assert torch.allclose(symmetric[0], symmetric[2])
assert torch.allclose(symmetric[1], torch.tensor(torch.log(torch.tensor(2.0))))
assert torch.isfinite(symmetric).all()
print(result)
