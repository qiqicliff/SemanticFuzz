import torch as _fctx_T

def _fctx_main():
    import torch

    x = torch.randn(3, 3, requires_grad=True)
    y = x ** 2
    z = y.sum()

    torch.autograd.grad_mode.set_multithreading_enabled(True)
    z.backward()
    grad1 = x.grad.clone()

    torch.autograd.grad_mode.set_multithreading_enabled(False)
    x.grad.zero_()
    z.backward()
    grad2 = x.grad.clone()

    assert grad1.shape == grad2.shape
    assert grad1.dtype == grad2.dtype
    assert torch.allclose(grad1, grad2, atol=1e-6)

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
