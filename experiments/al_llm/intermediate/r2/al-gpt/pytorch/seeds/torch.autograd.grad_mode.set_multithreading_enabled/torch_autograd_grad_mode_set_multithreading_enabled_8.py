import torch

torch.manual_seed(1)
x = torch.randn(4, requires_grad=True)
loss = (x ** 3).sum()
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    outer = torch.autograd.grad(loss, x, retain_graph=True)[0]
    with torch.autograd.grad_mode.set_multithreading_enabled(True):
        inner = torch.autograd.grad(loss, x, retain_graph=True)[0]
    restored = torch.autograd.grad(loss, x, retain_graph=True)[0]
expected = 3 * x.detach().square()
assert torch.allclose(outer, expected)
assert torch.allclose(inner, expected)
assert torch.allclose(restored, expected)
matrix = torch.randn(2, 4, requires_grad=True)
value = (matrix @ matrix.t()).trace()
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    gradient = torch.autograd.grad(value, matrix)[0]
assert gradient.shape == matrix.shape
assert torch.allclose(gradient, 2 * matrix.detach())
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    scalar = matrix.pow(2).mean()
    mean_gradient = torch.autograd.grad(scalar, matrix)[0]
assert torch.allclose(mean_gradient, 2 * matrix.detach() / matrix.numel())
print("nested multithreading context test passed")
