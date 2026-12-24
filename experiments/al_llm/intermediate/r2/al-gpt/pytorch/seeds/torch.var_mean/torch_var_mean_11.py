import torch

x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var, mean = torch.var_mean(x, dim=0, correction=0, keepdim=True)
assert isinstance(var, torch.Tensor)
assert isinstance(mean, torch.Tensor)
assert var.shape == (1, 3)
assert mean.shape == (1, 3)
assert torch.allclose(mean, torch.tensor([[2.5, 3.5, 4.5]]))
assert torch.allclose(var, torch.tensor([[2.25, 2.25, 2.25]]))
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert (var >= 0).all()
assert var.dtype == torch.float32
assert mean.dtype == torch.float32
assert x.shape == (2, 3)
assert x.numel() == 6
