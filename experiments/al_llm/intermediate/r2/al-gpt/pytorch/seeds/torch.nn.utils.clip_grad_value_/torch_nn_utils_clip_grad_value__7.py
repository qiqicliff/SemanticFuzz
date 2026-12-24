import torch
p1 = torch.nn.Parameter(torch.zeros(2))
p2 = torch.nn.Parameter(torch.zeros(2))
p3 = torch.nn.Parameter(torch.zeros(2))
p1.grad = torch.tensor([-4.0, 1.0])
p3.grad = torch.tensor([2.0, -3.0])
grad_refs = (p1.grad, p3.grad)
torch.nn.utils.clip_grad_value_((p for p in [p1, p2, p3]), clip_value=0.0, foreach=False)
assert p1.grad is grad_refs[0]
assert p3.grad is grad_refs[1]
assert p2.grad is None
assert torch.equal(p1.grad, torch.zeros(2))
assert torch.equal(p3.grad, torch.zeros(2))
