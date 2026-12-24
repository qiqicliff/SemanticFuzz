import torch
torch.manual_seed(51)
x = torch.linspace(-3, 4, steps=14, dtype=torch.float64).reshape(7, 2)
original = x.clone()
var, mean = torch.var_mean(x, dim=1, correction=1, keepdim=True)
assert var.shape == (7, 1)
assert mean.shape == (7, 1)
assert torch.equal(x, original)
assert var.dtype == torch.float64
assert mean.dtype == torch.float64
expected_var = torch.var(x, dim=1, correction=1, keepdim=True)
expected_mean = torch.mean(x, dim=1, keepdim=True)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert torch.all(var >= 0)
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert torch.isfinite(x).all()
