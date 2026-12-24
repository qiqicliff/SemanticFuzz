import torch

input_tensor = torch.empty((0, 3, 2), dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, device="cpu")
assert result.shape == input_tensor.shape
assert result.numel() == 0
assert result.dtype == input_tensor.dtype
assert result.layout == torch.strided
assert result.device.type == "cpu"
assert not result.requires_grad
assert result.is_contiguous()
