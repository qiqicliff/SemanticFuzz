import torch
p = torch.nn.Parameter(torch.zeros(4))
p.grad = torch.tensor([1.25, -2.5, 2.0, 0.0])
original_grad = p.grad
torch.nn.utils.clip_grad_value_([p], clip_value=2.0, foreach=False)
expected = torch.tensor([1.25, -2.0, 2.0, 0.0])
assert p.grad is original_grad
assert torch.equal(p.grad, expected)
assert p.grad[0].item() == 1.25
assert p.grad[1].item() == -2.0
assert p.grad[2].item() == 2.0
assert p.grad[3].item() == 0.0
assert torch.all(p.grad.abs() <= 2.0)
