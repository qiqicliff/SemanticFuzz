import torch
torch.manual_seed(37)
x = torch.randn(2, 3, 4, 5, dtype=torch.float32)
original = x.clone()
var, mean = torch.var_mean(x, dim=-2, correction=2, keepdim=True)
assert var.shape == (2, 3, 1, 5)
assert mean.shape == (2, 3, 1, 5)
assert torch.equal(x, original)
assert var.dtype == torch.float32
assert mean.dtype == torch.float32
expected_var = torch.var(x, dim=-2, correction=2, keepdim=True)
expected_mean = torch.mean(x, dim=-2, keepdim=True)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert torch.all(var >= 0)
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert torch.isfinite(x).all()
