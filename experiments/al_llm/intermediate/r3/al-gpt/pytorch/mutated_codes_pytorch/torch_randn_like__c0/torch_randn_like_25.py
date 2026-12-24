import torch
input_tensor = torch.randn(2, 3, 4, 5, dtype=torch.float32)
input_tensor = input_tensor.contiguous(memory_format=torch.channels_last)
result = torch.randn_like(input_tensor, memory_format=torch.channels_last)
print(result.shape)
print(result.stride())
print(result.dtype)
print(result.layout)
print(result.device)
assert result.shape == input_tensor.shape
assert result.is_contiguous(memory_format=torch.channels_last)
assert result.dtype == input_tensor.dtype
