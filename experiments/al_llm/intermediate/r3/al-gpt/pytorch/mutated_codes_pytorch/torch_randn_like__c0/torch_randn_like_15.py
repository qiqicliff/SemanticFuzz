import torch
torch.manual_seed(1)
input_tensor = torch.empty((2, 6), dtype=torch.float64, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, layout=torch.strided, device="cpu", requires_grad=True)
assert result.size() == input_tensor.size()
assert result.dtype == torch.float64
assert result.device.type == "cpu"
assert result.layout is torch.strided
assert result.requires_grad is True
assert torch.isfinite(result).all()
loss = result.square().mean()
loss.backward()
assert result.grad is not None
print(loss.item())
