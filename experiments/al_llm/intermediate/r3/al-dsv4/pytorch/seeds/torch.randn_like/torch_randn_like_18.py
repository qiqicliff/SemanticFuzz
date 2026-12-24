import torch

input_tensor = torch.randn(4, 4, 4, dtype=torch.float64, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False, memory_format=torch.preserve_format)

print("shape:", result.shape)
print("dtype:", result.dtype)
print("device:", result.device)
print("requires_grad:", result.requires_grad)
print("numel:", result.numel())
print("sum:", result.sum().item())
print("done")
