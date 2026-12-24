import torch

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()
torch.autograd.grad_mode.set_multithreading_enabled(True)
z.backward()
assert x.grad is not None
assert x.grad.shape == x.shape
assert torch.allclose(x.grad, 2 * x.detach())
torch.autograd.grad_mode.set_multithreading_enabled(False)
x.grad = None
(x ** 3).sum().backward()
assert x.grad is not None
assert torch.allclose(x.grad, 3 * x.detach() ** 2)
assert torch.isfinite(x.grad).all()
print("multithreaded and single-threaded backward passed")
torch.autograd.grad_mode.set_multithreading_enabled(True)
assert x.grad is not None
print(x.grad.norm().item())
torch.autograd.grad_mode.set_multithreading_enabled(False)
assert x.grad.shape == (3, 3)
assert z.ndim == 0
print("gradient shape:", tuple(x.grad.shape))
print("gradient norm:", x.grad.norm().item())
assert z.item() >= 0
print("scalar output:", z.item())
torch.autograd.grad_mode.set_multithreading_enabled(True)
print("backward modes exercised")
