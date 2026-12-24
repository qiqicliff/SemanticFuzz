import torch
input_data = torch.tensor([[0.0, 0.5], [1.0, -1.0]], dtype=torch.float64)
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.ndim == 2
assert result[0, 0].item() == 1.0
assert torch.allclose(result[1, 0], result[1, 1])
assert torch.all(result > 0)
assert torch.all(result <= 1)
assert torch.isfinite(result).all()
assert result.dtype == input_data.dtype
assert result.device == input_data.device
