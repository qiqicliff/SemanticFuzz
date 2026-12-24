import torch
input_data = torch.empty((0, 3), dtype=torch.float32)
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert result.numel() == 0
assert result.is_contiguous()
assert result.device == input_data.device
assert torch.isfinite(result).all()
