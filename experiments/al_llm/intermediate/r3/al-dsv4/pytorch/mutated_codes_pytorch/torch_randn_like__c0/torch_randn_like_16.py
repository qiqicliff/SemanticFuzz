import torch

input_tensor = torch.randn(3, 4, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)

print("shape:", result.shape)
print("dtype:", result.dtype)
print("device:", result.device)
print("requires_grad:", result.requires_grad)
print("mean:", result.mean().item())
print("std:", result.std().item())
print("done")
