import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
dims = (0, 2)
var, mean = torch.var_mean(input_data, dim=dims, correction=1, keepdim=True)

expected_shape = (1, 4, 1)
assert var.shape == expected_shape
assert mean.shape == expected_shape
assert var.dtype == input_data.dtype
assert mean.dtype == input_data.dtype
assert torch.isfinite(var).all()
assert torch.isfinite(mean).all()

reference_mean = input_data.mean(dim=dims, keepdim=True)
reference_var = ((input_data - reference_mean) ** 2).sum(dim=dims, keepdim=True) / (3 * 5 - 1)
assert torch.allclose(mean, reference_mean)
assert torch.allclose(var, reference_var)

var_flat, mean_flat = torch.var_mean(input_data, dim=dims, correction=1, keepdim=False)
assert var_flat.shape == (4,)
assert mean_flat.shape == (4,)
assert torch.allclose(var_flat, var.squeeze(0).squeeze(-1))
assert torch.allclose(mean_flat, mean.squeeze(0).squeeze(-1))
