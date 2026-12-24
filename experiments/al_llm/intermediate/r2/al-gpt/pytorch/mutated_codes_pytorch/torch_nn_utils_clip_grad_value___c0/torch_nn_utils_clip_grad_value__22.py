import torch
from torch.nn.utils import clip_grad_value_
p1 = torch.nn.Parameter(torch.ones(2))
p2 = torch.nn.Parameter(torch.ones(3))
p1.grad = torch.tensor([-1.0, 0.5])
p2.grad = torch.tensor([2.0, -0.25, 0.0])
grad_refs = [p1.grad, p2.grad]
result = clip_grad_value_([p1, p2], 0.0, foreach=False)
assert result is None
assert p1.grad is grad_refs[0]
assert p2.grad is grad_refs[1]
assert torch.count_nonzero(p1.grad).item() == 0
assert torch.count_nonzero(p2.grad).item() == 0
