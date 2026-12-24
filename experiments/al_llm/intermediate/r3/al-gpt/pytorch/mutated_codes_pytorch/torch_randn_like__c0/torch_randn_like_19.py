import torch
torch.manual_seed(1)
input_tensor = torch.empty((2, 3), dtype=torch.float64, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, requires_grad=True)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert result.device == input_tensor.device
assert result.layout == torch.strided
assert result.requires_grad is True
print(result.mean())
