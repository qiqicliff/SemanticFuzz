import torch

input_tensor = torch.randn(4, 2, dtype=torch.float32)
result = torch.randn_like(input_tensor, requires_grad=True)
assert result.shape == input_tensor.shape
assert result.requires_grad
assert result.grad_fn is None
result.sum().backward()
assert result.grad is not None
