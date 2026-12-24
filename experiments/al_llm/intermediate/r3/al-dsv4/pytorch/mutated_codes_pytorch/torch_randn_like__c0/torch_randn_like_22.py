import torch

input_tensor = torch.randn(2, 4, 8, 8, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False, memory_format=torch.contiguous_format)
print(result.shape)
print(result.dtype)
print(result.device)
print(result.layout)
print(result.requires_grad)
print(result.is_contiguous())
print(result.stride())
print(result.size(1))
