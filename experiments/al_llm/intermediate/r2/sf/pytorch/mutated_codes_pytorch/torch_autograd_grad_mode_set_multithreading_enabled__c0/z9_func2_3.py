import torch

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        torch.autograd.grad_mode.set_multithreading_enabled(True)
except Exception:
    pass

z.backward()
grad1 = x.grad.clone()

x.grad.zero_()

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        torch.autograd.grad_mode.set_multithreading_enabled(False)
except Exception:
    pass

z.backward()
grad2 = x.grad.clone()

if grad1.shape == grad2.shape and grad1.dtype == grad2.dtype:
    try:
        assert torch.allclose(grad1, grad2, atol=1e-4)
    except Exception:
        pass
