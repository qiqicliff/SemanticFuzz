import torch

input_tensor = torch.randn(2, 3, dtype=torch.float64)
result = torch.randn_like(input_tensor, dtype=torch.float32, requires_grad=True)
print(result.shape)
print(result.dtype)
print(result.requires_grad)
loss = result.square().mean()
loss.backward()
print(result.grad.shape)
print(result.device)
print(result.layout)
