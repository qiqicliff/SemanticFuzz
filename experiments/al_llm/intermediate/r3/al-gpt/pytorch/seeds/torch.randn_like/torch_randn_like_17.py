import torch
torch.manual_seed(3)
input_tensor = torch.randn((2, 3, 4, 5), dtype=torch.float32)
result = torch.randn_like(input_tensor, memory_format=torch.channels_last, requires_grad=False)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert result.layout is torch.strided
assert result.device.type == "cpu"
assert result.requires_grad is False
assert result.is_contiguous(memory_format=torch.channels_last)
assert torch.isfinite(result).all()
assert result.numel() == input_tensor.numel()
print(result.shape)
