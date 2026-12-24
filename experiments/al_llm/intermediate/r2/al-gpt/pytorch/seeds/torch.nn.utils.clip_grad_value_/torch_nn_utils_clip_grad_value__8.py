import torch
p = torch.nn.Parameter(torch.zeros(2, 3))
p.grad = torch.tensor([[-2.0, -0.5, 0.0], [0.5, 2.0, 1.5]])
original_grad = p.grad
result = torch.nn.utils.clip_grad_value_([p], 1.0)
assert result is None
assert p.grad is original_grad
expected = torch.tensor([[-1.0, -0.5, 0.0], [0.5, 1.0, 1.0]])
assert torch.equal(p.grad, expected)
assert p.grad.shape == (2, 3)
assert p.grad.dtype == torch.float32
assert torch.all(p.grad.abs() <= 1.0)
assert p.grad.device == p.device
