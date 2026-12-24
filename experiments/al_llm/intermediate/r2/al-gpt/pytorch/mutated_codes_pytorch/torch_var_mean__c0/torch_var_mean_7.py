import torch
torch.manual_seed(3)
input_data = torch.randn(2, 3, 4, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=-1, correction=1, keepdim=True)
assert tuple(var.shape) == (2, 3, 1)
assert tuple(mean.shape) == (2, 3, 1)
expected_var = torch.var(input_data, dim=-1, correction=1, keepdim=True)
expected_mean = torch.mean(input_data, dim=-1, keepdim=True)
assert torch.allclose(var, expected_var)
assert torch.allclose(mean, expected_mean)
assert var.dtype == torch.float32
assert mean.dtype == torch.float32
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()
assert torch.all(var >= 0)
assert input_data.ndim == 3
