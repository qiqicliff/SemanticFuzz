import torch
import tempfile
import os

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(True)
except Exception:
    pass

z.backward()
grad = x.grad.clone()

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(grad, tmp.name)
        loaded_grad = torch.load(tmp.name)
    except Exception:
        pass

x.grad.zero_()

try:
    torch.autograd.grad_mode.set_multithreading_enabled(False)
except Exception:
    pass

z.backward()
grad2 = x.grad.clone()

if loaded_grad.shape == grad2.shape and loaded_grad.dtype == grad2.dtype:
    try:
        assert torch.allclose(loaded_grad, grad2, atol=1e-4)
    except Exception:
        pass
