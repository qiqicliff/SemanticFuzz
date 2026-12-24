import torch
torch.manual_seed(3)
input_tensor = torch.randn((2, 2, 3), dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, memory_format=torch.contiguous_format, requires_grad=True)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.device == input_tensor.device
assert result.is_contiguous()
assert result.requires_grad is True
loss = result.square().sum()
loss.backward()
print(result.grad.shape)
