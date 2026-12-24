import torch

torch.manual_seed(7)
a = torch.randn(3, 3, requires_grad=True)
b = torch.randn(3, 3, requires_grad=True)
output = (a @ b).pow(2).sum()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    grads = torch.autograd.grad(output, (a, b))
assert grads[0].shape == a.shape
assert grads[1].shape == b.shape
assert torch.isfinite(grads[0]).all()
assert torch.isfinite(grads[1]).all()

a2 = torch.randn(3, 3, requires_grad=True)
b2 = torch.randn(3, 3, requires_grad=True)
output2 = (a2 @ b2).pow(2).sum()

with torch.autograd.grad_mode.set_multithreading_enabled(False):
    grads2 = torch.autograd.grad(output2, (a2, b2))
assert torch.allclose(grads[0], grads2[0], atol=1e-5)
assert torch.allclose(grads[1], grads2[1], atol=1e-5)

c = torch.randn(5, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    grad_c, = torch.autograd.grad(c.cos().sum(), c)
assert grad_c.shape == c.shape
assert torch.isfinite(grad_c).all()
