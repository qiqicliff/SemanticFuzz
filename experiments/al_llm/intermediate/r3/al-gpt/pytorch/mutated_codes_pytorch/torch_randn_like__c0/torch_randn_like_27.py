import torch
input_tensor = torch.randn(3, 4, 5, dtype=torch.float32)
result = torch.randn_like(input_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert torch.allclose(result.mean(), torch.tensor(0.0), atol=0.5)
assert torch.allclose(result.var(), torch.tensor(1.0), atol=0.5)
assert result.requires_grad is False
assert result.device == input_tensor.device
assert result.layout == torch.strided
assert result.numel() == input_tensor.numel()
assert torch.isfinite(result).all()
