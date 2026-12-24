import torch
from torch.autograd.grad_mode import set_multithreading_enabled

torch.manual_seed(4)
x = torch.randn(5, requires_grad=True)
with set_multithreading_enabled(False):
    first = (x ** 3).sum()
    grad_first = torch.autograd.grad(first, x, create_graph=True)[0]
    with set_multithreading_enabled(True):
        second = (grad_first ** 2).sum()
        grad_second = torch.autograd.grad(second, x)[0]
    with set_multithreading_enabled(False):
        third = (x ** 2 + x).sum()
        grad_third = torch.autograd.grad(third, x)[0]
assert torch.allclose(grad_first, 3 * x.square())
expected_second = 18 * x.pow(3)
assert torch.allclose(grad_second, expected_second)
assert torch.allclose(grad_third, 2 * x + 1)
print(grad_first)
print(grad_second)
print(grad_third)
print(first.item())
print(second.item())
print(third.item())
print("nested contexts passed")
