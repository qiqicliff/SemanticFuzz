import torch

torch.manual_seed(11)
x = torch.randn(4, 4, requires_grad=True)
hidden = torch.relu(x @ x)
loss = hidden.square().mean()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    grad_x, = torch.autograd.grad(loss, x)
assert grad_x.shape == x.shape
assert torch.isfinite(grad_x).all()

torch.manual_grad_mode = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
grad_x2, = torch.autograd.grad(loss, x)
assert torch.allclose(grad_x, grad_x2, atol=1e-6)

v = torch.randn(3, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    grad_v, = torch.autograd.grad((v.tanh() * v).sum(), v)
assert grad_v.shape == v.shape
assert torch.isfinite(grad_v).all()

w = torch.randn(2, 2, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    (w.sin().sum()).backward()
assert w.grad is not None
assert torch.isfinite(w.grad).all()
