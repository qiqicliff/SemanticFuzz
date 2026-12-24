import torch
p1 = torch.nn.Parameter(torch.zeros(3))
p2 = torch.nn.Parameter(torch.zeros(3))
p1.grad = torch.tensor([-5.0, 1.5, 0.0])
p2.grad = None
grad_ref = p1.grad
torch.nn.utils.clip_grad_value_([p1, p2], clip_value=2.0)
assert p1.grad is grad_ref
assert p2.grad is None
assert torch.equal(p1.grad, torch.tensor([-2.0, 1.5, 0.0]))
assert p1.grad[0].item() == -2.0
assert p1.grad[1].item() == 1.5
assert p1.grad[2].item() == 0.0
print("missing gradient handled")
