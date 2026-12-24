import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.device == input_tensor.device
assert result.layout == torch.strided
assert not result.requires_grad
assert torch.isfinite(result).all()
assert abs(result.mean().item()) < 1.0
