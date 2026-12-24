import torch

x = torch.randn(2, 3, 4, dtype=torch.float32)
var, mean = torch.var_mean(x, dim=(0, 2), correction=1, keepdim=True)
assert isinstance(var, torch.Tensor)
assert isinstance(mean, torch.Tensor)
assert var.shape == (1, 3, 1)
assert mean.shape == (1, 3, 1)
assert torch.allclose(mean, x.mean(dim=(0, 2), keepdim=True))
assert torch.allclose(var, x.var(dim=(0, 2), correction=1, keepdim=True))
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert (var >= 0).all()
assert var.dtype == torch.float32
assert mean.dtype == torch.float32
assert x.shape == (2, 3, 4)
assert x.numel() == 24
