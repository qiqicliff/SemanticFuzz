import torch

input_tensor = torch.randn(2, 3, 4, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, memory_format=torch.channels_last, device="cpu")
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.layout == torch.strided
assert result.is_contiguous(memory_format=torch.channels_last)

assert torch.isfinite(result).all()
