import torch
from torch.autograd import grad

def make_graph():
    values = torch.arange(1.0, 10.0).reshape(3, 3)
    x = values.clone().requires_grad_()
    y = x.square()
    z = (y * torch.tensor(2.0)).sum()
    return x, z

def calculate(mode):
    torch.autograd.grad_mode.set_multithreading_enabled(mode)
    x, z = make_graph()
    result = grad(z, x, create_graph=True)[0]
    second = grad(result.sum(), x)[0]
    return result.detach(), second.detach()

initial = torch.autograd.grad_mode.get_multithreading_enabled()
try:
    enabled_grad, enabled_second = calculate(True)
    disabled_grad, disabled_second = calculate(False)
    expected_grad = 4.0 * torch.arange(1.0, 10.0).reshape(3, 3)
    expected_second = torch.full((3, 3), 4.0)
    assert torch.allclose(enabled_grad, expected_grad)
    assert torch.allclose(disabled_grad, expected_grad)
    assert torch.allclose(enabled_second, expected_second)
    assert torch.allclose(disabled_second, expected_second)
    assert torch.equal(enabled_grad, disabled_grad)
    assert torch.equal(enabled_second, disabled_second)
finally:
    torch.autograd.grad_mode.set_multithreading_enabled(initial)

print("multithreaded backward results match:", torch.equal(enabled_grad, disabled_grad))
print("second derivatives match:", torch.equal(enabled_second, disabled_second))
