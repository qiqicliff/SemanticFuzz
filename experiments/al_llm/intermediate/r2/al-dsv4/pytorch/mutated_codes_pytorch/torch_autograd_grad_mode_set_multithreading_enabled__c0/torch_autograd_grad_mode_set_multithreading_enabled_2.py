import torch

x = torch.randn(3, 3, requires_grad=True)
y = x.pow(3).sum()

torch.autograd.grad_mode.set_multithreading_enabled(True)
g1 = torch.autograd.grad(y, x, create_graph=True)[0]

torch.autograd.grad_mode.set_multithreading_enabled(False)
g2 = torch.autograd.grad(y, x, create_graph=True)[0]

print("equal:", torch.allclose(g1, g2))

torch.autograd.grad_mode.set_multithreading_enabled(True)
s1 = g1.sum()
s1.backward()
grad_after_true = x.grad.clone()

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
s2 = g2.sum()
s2.backward()
grad_after_false = x.grad.clone()

print("double backward equal:", torch.allclose(grad_after_true, grad_after_false))

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
