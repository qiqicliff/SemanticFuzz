import torch
a = torch.nn.Parameter(torch.ones(4))
b = torch.nn.Parameter(torch.ones(2, 2))
a.grad = torch.tensor([-0.1, 0.2, -0.3, 0.4])
b.grad = torch.tensor([[3.0, -3.0], [0.25, -0.25]])
ga, gb = a.grad, b.grad
torch.nn.utils.clip_grad_value_([a, b], 0.5, foreach=False)
assert a.grad is ga
assert b.grad is gb
assert torch.equal(a.grad, torch.tensor([-0.1, 0.2, -0.3, 0.4]))
assert torch.equal(b.grad, torch.tensor([[0.5, -0.5], [0.25, -0.25]]))
assert torch.all(a.grad.abs() <= 0.5)
assert torch.all(b.grad.abs() <= 0.5)
