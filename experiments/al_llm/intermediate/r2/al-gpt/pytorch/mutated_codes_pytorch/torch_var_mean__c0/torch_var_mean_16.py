import torch
torch.manual_seed(11)
x = torch.randn(2, 3, 4, dtype=torch.float32)
original = x.clone()
var, mean = torch.var_mean(x, dim=1, correction=1, keepdim=True)
assert var.shape == (2, 1, 4)
assert mean.shape == (2, 1, 4)
assert torch.equal(x, original)
assert var.dtype == torch.float32
assert mean.dtype == torch.float32
expected_var = torch.var(x, dim=1, correction=1, keepdim=True)
expected_mean = torch.mean(x, dim=1, keepdim=True)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert torch.all(var >= 0)
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert torch.isfinite(x).all()
