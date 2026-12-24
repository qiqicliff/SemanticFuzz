import torch
p = torch.nn.Parameter(torch.zeros(2, 3))
p.grad = torch.tensor([[2.0, -3.0, 0.5], [-0.2, 1.0, -1.5]])
original_grad = p.grad
torch.nn.utils.clip_grad_value_([p], clip_value=1.0)
expected = torch.tensor([[1.0, -1.0, 0.5], [-0.2, 1.0, -1.0]])
assert p.grad is original_grad
assert torch.equal(p.grad, expected)
assert torch.all(p.grad.abs() <= 1.0)
assert p.grad.shape == (2, 3)
assert p.grad.dtype == torch.float32
assert p.grad.requires_grad is False
assert p.grad.grad_fn is None
