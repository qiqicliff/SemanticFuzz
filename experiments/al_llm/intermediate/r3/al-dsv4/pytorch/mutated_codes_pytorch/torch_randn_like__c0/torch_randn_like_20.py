import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("device:", result.device)
print("layout:", result.layout)
print("requires_grad:", result.requires_grad)
print("same:", torch.equal(result, input_tensor))
print("size:", result.size())
print("numel:", result.numel())
