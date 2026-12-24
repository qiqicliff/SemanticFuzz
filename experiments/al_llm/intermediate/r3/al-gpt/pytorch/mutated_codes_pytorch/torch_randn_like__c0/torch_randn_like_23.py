import torch
input_tensor = torch.randn(3, 4, 5, dtype=torch.float32)
result = torch.randn_like(input_tensor)
print(result.shape)
print(result.dtype)
print(result.layout)
print(result.device)
print(result.requires_grad)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
