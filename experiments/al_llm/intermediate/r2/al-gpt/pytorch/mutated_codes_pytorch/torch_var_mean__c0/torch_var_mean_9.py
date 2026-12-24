import torch

x = torch.randn(2, 3, 4, dtype=torch.float64)
var, mean = torch.var_mean(x, dim=1, correction=0, keepdim=False)
assert isinstance(var, torch.Tensor)
assert isinstance(mean, torch.Tensor)
assert var.shape == (2, 4)
assert mean.shape == (2, 4)
assert torch.allclose(mean, x.mean(dim=1))
assert torch.allclose(var, x.var(dim=1, correction=0))
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert (var >= 0).all()
assert var.dtype == torch.float64
assert mean.dtype == torch.float64
assert x.shape == (2, 3, 4)
assert x.ndim == 3
