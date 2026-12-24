import torch

input_tensor = torch.randn(5, 6, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float16, layout=torch.strided, device="cpu", requires_grad=False)

print(result)
print(result.dtype)
print(result.layout)
print(result.shape)
