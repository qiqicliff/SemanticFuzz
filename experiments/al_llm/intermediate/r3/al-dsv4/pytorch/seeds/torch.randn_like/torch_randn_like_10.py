import torch
input_tensor = torch.randn(2, 3, 4, 5)
result = torch.randn_like(input_tensor, memory_format=torch.channels_last)
print(result.shape)
print(result.is_contiguous(memory_format=torch.channels_last))
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.device == input_tensor.device
assert result.layout == input_tensor.layout
assert not result.requires_grad
assert result.numel() == input_tensor.numel()
print(result)
