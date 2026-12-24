import torch

input_tensor = torch.randn(3, 3, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, layout=torch.strided, device="cpu", requires_grad=True, memory_format=torch.preserve_format)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("requires_grad:", result.requires_grad)
loss = result.pow(2).mean()
loss.backward()
print("loss:", loss.item())
print("grad exists:", result.grad is not None)
print("done")
