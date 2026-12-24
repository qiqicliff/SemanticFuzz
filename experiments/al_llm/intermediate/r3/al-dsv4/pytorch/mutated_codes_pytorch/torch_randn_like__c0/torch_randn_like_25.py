import torch

input_tensor = torch.randn(2, 3, 4, 5, dtype=torch.float64, device="cpu")
input_tensor = input_tensor.to(memory_format=torch.channels_last)
result = torch.randn_like(input_tensor, memory_format=torch.preserve_format)

print(result.size())
print(result.stride())
print(result.dtype)
print(result.is_contiguous(memory_format=torch.channels_last))
