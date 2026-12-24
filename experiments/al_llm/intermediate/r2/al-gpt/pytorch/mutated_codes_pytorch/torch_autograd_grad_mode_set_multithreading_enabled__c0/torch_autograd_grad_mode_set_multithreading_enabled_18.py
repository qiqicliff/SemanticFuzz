import torch
from torch.autograd.grad_mode import set_multithreading_enabled

torch.manual_seed(0)
x = torch.randn(3, 3, requires_grad=True)
y = x.square()
z = y.sum()
with set_multithreading_enabled(True):
    grad_true = torch.autograd.grad(z, x, retain_graph=True)[0]
with set_multithreading_enabled(False):
    grad_false = torch.autograd.grad(z, x)[0]
assert torch.allclose(grad_true, grad_false)
assert torch.equal(grad_true, 2 * x)
print(grad_true)
print(grad_false)
print("basic toggle passed")
value = grad_true.abs().sum().item()
assert value >= 0
print(value)
print(x.requires_grad)
print(y.shape)
print(z.item())
print("done")
