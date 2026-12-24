import torch
input_tensor = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
result = torch.randn_like(input_tensor, dtype=torch.float32, device="cpu", requires_grad=True)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert result.device.type == "cpu"
assert result.requires_grad
assert result.layout == torch.strided
assert torch.isfinite(result).all()
loss = result.sum()
loss.backward()
assert result.grad is not None
assert result.grad.shape == result.shape
