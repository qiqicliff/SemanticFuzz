import torch
p1 = torch.nn.Parameter(torch.zeros(2))
p2 = torch.nn.Parameter(torch.zeros(2))
p1.grad = torch.tensor([-2.0, 0.25])
p2.grad = torch.tensor([0.75, 3.0])
refs = (p1.grad, p2.grad)
torch.nn.utils.clip_grad_value_([p1, p2], clip_value=0.5, foreach=False)
assert p1.grad is refs[0]
assert p2.grad is refs[1]
assert torch.allclose(p1.grad, torch.tensor([-0.5, 0.25]))
assert torch.allclose(p2.grad, torch.tensor([0.5, 0.5]))
assert p1.grad.min().item() >= -0.5
assert p2.grad.max().item() <= 0.5
print("multiple tensor clipping passed")
