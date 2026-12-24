import torch
input_tensor = torch.randn(2, 6, dtype=torch.float64)
result = torch.randn_like(input_tensor, dtype=torch.float32, requires_grad=True)
print(result.shape)
print(result.dtype)
print(result.requires_grad)
print(result.layout)
print(result.device)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert result.requires_grad
