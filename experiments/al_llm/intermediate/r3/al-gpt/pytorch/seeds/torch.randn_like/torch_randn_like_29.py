import torch
input_tensor = torch.empty_strided((2, 3), (1, 2), dtype=torch.float32)
result = torch.randn_like(input_tensor, memory_format=torch.preserve_format)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.layout == input_tensor.layout
assert result.stride() == input_tensor.stride()
assert result.device == input_tensor.device
assert not result.requires_grad
assert torch.isfinite(result).all()
assert result.numel() == 6
assert result.std() > 0
