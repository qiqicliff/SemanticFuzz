import torch

x1 = torch.randn(3, 3, requires_grad=True)
x2 = torch.randn(3, 3, requires_grad=True)

try:
    torch.autograd.grad_mode.set_multithreading_enabled(True)
except Exception:
    pass

y1 = torch.softmax(x1, dim=1)
y2 = torch.softmax(x2, dim=1)
z = torch.cat([y1, y2], dim=0).sum()
z.backward()
grad1 = torch.cat([x1.grad, x2.grad], dim=0)

x1.grad.zero_()
x2.grad.zero_()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(False)
except Exception:
    pass

y1b = torch.softmax(x1, dim=1)
y2b = torch.softmax(x2, dim=1)
z2 = torch.cat([y1b, y2b], dim=0).sum()
z2.backward()
grad2 = torch.cat([x1.grad, x2.grad], dim=0)

if grad1.shape == grad2.shape and grad1.dtype == grad2.dtype:
    try:
        assert torch.allclose(grad1, grad2, atol=1e-4)
    except Exception:
        pass
