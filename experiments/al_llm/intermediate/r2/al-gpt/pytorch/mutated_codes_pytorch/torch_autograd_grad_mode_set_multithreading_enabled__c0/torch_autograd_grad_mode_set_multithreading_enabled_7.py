import torch

torch.manual_seed(0)
x = torch.randn(3, 3, requires_grad=True)
y = x.square()
z = y.sum()
before = torch.autograd.grad_mode.set_multithreading_enabled(True)
assert before is not None
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    first = torch.autograd.grad(z, x, retain_graph=True)[0]
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    second = torch.autograd.grad(z, x, retain_graph=True)[0]
after = torch.autograd.grad_mode.set_multithreading_enabled(True)
assert after is not None
expected = 2 * x.detach()
assert torch.allclose(first, expected)
assert torch.allclose(second, expected)
assert first.shape == (3, 3)
assert second.shape == (3, 3)
u = (x * 3).sum()
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    third = torch.autograd.grad(u, x)[0]
assert torch.equal(third, torch.full_like(x, 3))
print("basic multithreading context test passed")
