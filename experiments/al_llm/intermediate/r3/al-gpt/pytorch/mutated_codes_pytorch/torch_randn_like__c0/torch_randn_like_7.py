import torch

source = torch.randn(3, 5, dtype=torch.float32)
result = torch.randn_like(source, requires_grad=True)
assert result.shape == source.shape
assert result.requires_grad
result.sum().backward()
assert result.grad is None
assert result.grad_fn is not None
