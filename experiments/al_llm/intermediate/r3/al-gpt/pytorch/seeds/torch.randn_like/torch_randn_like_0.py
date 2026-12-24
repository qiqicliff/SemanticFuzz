import torch

input_tensor = torch.randn(3, 4, 5)
result = torch.randn_like(input_tensor)
print(result.shape)
print(result.dtype)
print(result.device)
print(result.layout)
print(result.requires_grad)
print(torch.all(result == result))
print(result.mean().item())
