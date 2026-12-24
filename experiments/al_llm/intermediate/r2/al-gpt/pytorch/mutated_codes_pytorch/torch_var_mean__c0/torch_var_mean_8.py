import torch

x = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(x, dim=None, correction=1, keepdim=False)
assert isinstance(var, torch.Tensor)
assert isinstance(mean, torch.Tensor)
assert var.ndim == 0
assert mean.ndim == 0
assert torch.allclose(mean, x.mean())
assert torch.allclose(var, x.var(correction=1))
assert torch.isfinite(var)
assert torch.isfinite(mean)
assert var >= 0
assert x.shape == (3, 4, 5)
assert x.dtype == torch.float32
assert mean.dtype == torch.float32
assert var.dtype == torch.float32
