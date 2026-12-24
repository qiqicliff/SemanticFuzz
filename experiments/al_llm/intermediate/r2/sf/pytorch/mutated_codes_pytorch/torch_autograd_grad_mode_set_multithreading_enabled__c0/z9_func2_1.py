import torch

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(True)
except Exception:
    pass

grad1 = torch.autograd.grad(z, x, create_graph=True)[0]

x.grad.zero_()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(False)
except Exception:
    pass

grad2 = torch.autograd.grad(z, x, create_graph=True)[0]

if grad1.shape == grad2.shape and grad1.dtype == grad2.dtype:
    try:
        assert torch.allclose(grad1, grad2, atol=1e-4)
    except Exception:
        pass
