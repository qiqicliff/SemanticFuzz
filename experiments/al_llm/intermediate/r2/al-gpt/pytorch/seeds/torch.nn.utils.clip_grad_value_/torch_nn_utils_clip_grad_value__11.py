import torch
p = torch.nn.Parameter(torch.randn(2))
q = torch.nn.Parameter(torch.randn(2))
p.grad = torch.tensor([1.0, -1.0])
q.grad = None
grad_ref = p.grad
torch.nn.utils.clip_grad_value_([p, q], clip_value=0.0, foreach=False)
assert p.grad is grad_ref
assert torch.equal(p.grad, torch.zeros_like(p.grad))
assert q.grad is None
assert p.grad.shape == (2,)
assert p.grad.dtype == torch.float32
assert torch.count_nonzero(p.grad).item() == 0
assert p.requires_grad and q.requires_grad
