import torch
input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor)
print(result.shape)
print(result.dtype)
print(result.device)
print(result.shape == input_tensor.shape)
print(torch.all(torch.isfinite(result)).item())
print(result.requires_grad)
