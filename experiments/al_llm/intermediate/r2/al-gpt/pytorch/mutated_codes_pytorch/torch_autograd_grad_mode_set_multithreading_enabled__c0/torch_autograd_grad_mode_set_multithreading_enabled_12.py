import torch

torch.manual_seed(1)
x = torch.randn(4, requires_grad=True)
loss = (x.pow(3) + x).sum()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    outer_enabled = torch.autograd.grad(loss, x, retain_graph=True)[0]
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        inner_disabled = torch.autograd.grad(loss, x, retain_graph=True)[0]
    restored_outer = torch.autograd.grad(loss, x)[0]

expected = 3 * x.pow(2) + 1
assert torch.allclose(outer_enabled, expected)
assert torch.allclose(inner_disabled, expected)
assert torch.allclose(restored_outer, expected)
assert torch.allclose(outer_enabled, inner_disabled)
assert torch.allclose(inner_disabled, restored_outer)
assert loss.ndim == 0
assert x.grad is None
print("nested contexts passed")
print(expected)
print(outer_enabled)
print(inner_disabled)
print(restored_outer)
print(loss.item())
print(x.tolist())
print(torch.isfinite(expected).all())
