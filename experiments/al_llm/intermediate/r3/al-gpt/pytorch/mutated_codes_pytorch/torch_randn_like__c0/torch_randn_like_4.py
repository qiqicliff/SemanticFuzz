import torch

input_tensor = torch.randn(2, 3, dtype=torch.float64, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, device="cpu", requires_grad=True)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float64
assert result.requires_grad
assert result.layout == torch.strided

loss = result.sum()
loss.backward()
assert result.grad is not None
