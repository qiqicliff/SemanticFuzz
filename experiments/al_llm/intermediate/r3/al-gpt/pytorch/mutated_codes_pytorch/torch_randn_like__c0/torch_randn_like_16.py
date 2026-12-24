import torch
torch.manual_seed(2)
base = torch.randn(4, 3, 2, dtype=torch.float32)
input_tensor = base.transpose(0, 1)
result = torch.randn_like(input_tensor, memory_format=torch.preserve_format)
assert result.shape == input_tensor.shape
assert result.stride() == input_tensor.stride()
assert result.dtype == input_tensor.dtype
assert result.layout == input_tensor.layout
assert result.device == input_tensor.device
assert result.requires_grad is False
assert torch.isfinite(result).all()
print(result.stride())
