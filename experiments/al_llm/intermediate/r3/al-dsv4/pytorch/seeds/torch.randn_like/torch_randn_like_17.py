import torch

input_tensor = torch.randn(2, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, layout=torch.strided, device="cpu", requires_grad=True, memory_format=torch.contiguous_format)

print("shape:", result.shape)
print("dtype:", result.dtype)
print("requires_grad:", result.requires_grad)
loss = result.sum()
loss.backward()
print("grad exists:", result.grad is not None)
print("done")
