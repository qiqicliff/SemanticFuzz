import torch

torch.manual_seed(23)
x = torch.randn(5, requires_grad=True)
torch.autograd.grad_mode.set_multithreading_enabled(False)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    first = (x ** 2).sum()
    first.backward()
assert torch.allclose(x.grad, 2 * x.detach())
assert torch.isfinite(x.grad).all()
x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
second = torch.relu(x).sum()
second.backward()
expected = (x.detach() > 0).to(x.dtype)
assert torch.allclose(x.grad, expected)
assert second.ndim == 0
torch.autograd.grad_mode.set_multithreading_enabled(True)
assert x.grad.shape == x.shape
print("squared gradient:", x.grad.tolist())
x.grad = None
third = (x.tanh() * 2).sum()
third.backward()
expected = 2 * (1 - x.detach().tanh() ** 2)
assert torch.allclose(x.grad, expected)
print("tanh gradient:", x.grad.tolist())
assert torch.isfinite(x.grad).all()
print("context and direct toggles verified")
print("final output:", third.item())
torch.autograd.grad_mode.set_multithreading_enabled(False)
print("all gradient checks passed")
