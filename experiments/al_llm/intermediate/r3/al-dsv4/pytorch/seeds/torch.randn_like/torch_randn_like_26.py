import torch

input_tensor = torch.randn(4, 4, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, requires_grad=True)

print(result.requires_grad)
print(result.dtype)
print(result.shape)
print(result.grad_fn)
