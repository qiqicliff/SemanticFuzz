import torch

input_tensor = torch.empty((2, 3), dtype=torch.float64, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, device="cpu", requires_grad=True)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float64
assert result.device.type == "cpu"
assert result.requires_grad
assert result.grad_fn is None
loss = result.sum()
loss.backward()
assert torch.all(result.grad == 1)
