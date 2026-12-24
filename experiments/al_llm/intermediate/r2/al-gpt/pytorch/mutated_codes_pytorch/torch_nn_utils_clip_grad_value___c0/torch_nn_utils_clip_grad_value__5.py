import torch
p1 = torch.nn.Parameter(torch.zeros(3))
p2 = torch.nn.Parameter(torch.zeros(3))
p1.grad = torch.tensor([0.1, 2.0, -3.0])
p2.grad = torch.tensor([4.0, -0.5, -2.0])
grad_refs = (p1.grad, p2.grad)
torch.nn.utils.clip_grad_value_([p1, p2], clip_value=0.5, foreach=True)
assert p1.grad is grad_refs[0]
assert p2.grad is grad_refs[1]
assert torch.equal(p1.grad, torch.tensor([0.1, 0.5, -0.5]))
assert torch.equal(p2.grad, torch.tensor([0.5, -0.5, -0.5]))
assert torch.all(p1.grad.abs() <= 0.5)
assert torch.all(p2.grad.abs() <= 0.5)
