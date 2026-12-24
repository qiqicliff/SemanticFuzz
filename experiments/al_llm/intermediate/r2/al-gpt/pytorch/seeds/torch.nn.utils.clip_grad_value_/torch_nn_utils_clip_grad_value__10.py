import torch
p = torch.nn.Parameter(torch.zeros(2, 2))
p.grad = torch.tensor([[0.25, 2.5], [-3.5, 2.0]])
original_grad = p.grad
torch.nn.utils.clip_grad_value_([p], clip_value=2.0, foreach=True)
assert p.grad is original_grad
expected = torch.tensor([[0.25, 2.0], [-2.0, 2.0]])
assert torch.equal(p.grad, expected)
assert torch.max(p.grad).item() <= 2.0
assert torch.min(p.grad).item() >= -2.0
assert p.grad.shape == (2, 2)
assert p.grad.device == p.device
assert p.grad.dtype == torch.float32
