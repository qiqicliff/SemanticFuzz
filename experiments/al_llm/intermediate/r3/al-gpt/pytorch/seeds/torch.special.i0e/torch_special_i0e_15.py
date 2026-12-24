import torch
input_data = torch.tensor([0.5, -2.0, 10.0], dtype=torch.float64, requires_grad=True)
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert torch.isfinite(result).all()
assert torch.all(result > 0)
result.sum().backward()
assert input_data.grad is not None
assert torch.isfinite(input_data.grad).all()
assert input_data.grad.shape == input_data.shape
assert result[0] > result[1] > result[2]
