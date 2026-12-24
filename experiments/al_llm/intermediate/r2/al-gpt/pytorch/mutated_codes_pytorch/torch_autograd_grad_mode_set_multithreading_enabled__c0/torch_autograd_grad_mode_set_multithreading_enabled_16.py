import torch

torch.manual_seed(11)
a = torch.randn(3, 3, requires_grad=True)
b = torch.randn(3, 3, requires_grad=True)
torch.autograd.grad_mode.set_multithreading_enabled(True)
loss = (a @ b).square().mean()
grad_a, grad_b = torch.autograd.grad(loss, (a, b))
assert grad_a.shape == a.shape
assert grad_b.shape == b.shape
assert torch.isfinite(grad_a).all()
assert torch.isfinite(grad_b).all()
torch.autograd.grad_mode.set_multithreading_enabled(False)
combined = (a @ b).sum()
combined.backward()
assert a.grad is not None
assert b.grad is not None
assert a.grad.shape == a.shape
assert b.grad.shape == b.shape
print("autograd.grad outputs:", grad_a.norm().item(), grad_b.norm().item())
print("backward gradients:", a.grad.norm().item(), b.grad.norm().item())
assert loss.ndim == 0
assert combined.ndim == 0
torch.autograd.grad_mode.set_multithreading_enabled(True)
assert torch.isfinite(a.grad).all()
assert torch.isfinite(b.grad).all()
print("matrix product gradients verified")
print("loss:", loss.item())
print("combined:", combined.item())
