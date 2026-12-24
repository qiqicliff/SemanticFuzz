import torch
import threading

torch.manual_seed(0)
x = torch.randn(3, 3, requires_grad=True)
y = x.square()
z = y.sum()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    g_true = torch.autograd.grad(z, x, retain_graph=True)[0]

with torch.autograd.grad_mode.set_multithreading_enabled(False):
    g_false = torch.autograd.grad(z, x)[0]

expected = 2 * x
assert torch.allclose(g_true, expected)
assert torch.allclose(g_false, expected)
assert g_true.shape == x.shape
assert g_false.shape == x.shape
assert torch.isfinite(g_true).all()
assert torch.isfinite(g_false).all()
print("basic gradients passed")
print(g_true)
print(g_false)
print(z.item())
print(x.requires_grad)
print(y.shape)
print(g_true.dtype)
print(g_false.dtype)
print(torch.equal(g_true, g_false))
