import torch

torch.manual_seed(7)
x = torch.randn(4, 2, requires_grad=True)
weights = torch.arange(1, 9, dtype=torch.float32).reshape(4, 2)
output = (x.sin() * weights).sum()
torch.autograd.grad_mode.set_multithreading_enabled(False)
output.backward()
expected = weights * x.detach().cos()
assert torch.allclose(x.grad, expected)
assert torch.isfinite(x.grad).all()
torch.autograd.grad_mode.set_multithreading_enabled(True)
x.grad = None
output = (x.exp() / 3).sum()
output.backward()
expected = x.detach().exp() / 3
assert torch.allclose(x.grad, expected)
assert x.grad.shape == x.shape
torch.autograd.grad_mode.set_multithreading_enabled(False)
assert output.ndim == 0
print("weighted sine gradient verified")
print("exponential gradient verified")
print("gradient sum:", x.grad.sum().item())
print("gradient mean:", x.grad.mean().item())
torch.autograd.grad_mode.set_multithreading_enabled(True)
assert torch.isfinite(x.grad).all()
print("threading mode toggled successfully")
print("input shape:", tuple(x.shape))
print("output:", output.item())
print("checks complete")
