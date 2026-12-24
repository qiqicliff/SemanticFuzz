import torch

p = torch.randn(6, requires_grad=True)
q = torch.randn(6, requires_grad=True)
loss = ((p * q) + p.square()).sum()

torch.autograd.grad_mode.set_multithreading_enabled(True)
grad_p, grad_q = torch.autograd.grad(loss, (p, q))
assert grad_p.shape == p.shape
assert grad_q.shape == q.shape
assert torch.isfinite(grad_p).all()
assert torch.isfinite(grad_q).all()

torch.autograd.grad_mode.set_multithreading_enabled(False)
grad_p2, grad_q2 = torch.autograd.grad(loss, (p, q))
assert torch.allclose(grad_p, grad_p2)
assert torch.allclose(grad_q, grad_q2)

r = torch.randn(2, 3, requires_grad=True)
s = (r.exp() + r).sum()
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    grad_r, = torch.autograd.grad(s, r)
assert grad_r.shape == r.shape
assert torch.isfinite(grad_r).all()

u = torch.randn(4, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    (u.pow(4).sum()).backward()
assert u.grad is not None
