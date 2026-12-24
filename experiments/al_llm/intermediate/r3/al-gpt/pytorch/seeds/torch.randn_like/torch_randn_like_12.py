import torch

input_tensor = torch.empty((4, 2), dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, layout=torch.strided, device="cpu")
assert result.shape == (4, 2)
assert result.dtype == torch.float64
assert result.layout == torch.strided
assert result.device == torch.device("cpu")
assert not result.requires_grad
assert torch.isfinite(result).all()
assert result.std().item() > 0
