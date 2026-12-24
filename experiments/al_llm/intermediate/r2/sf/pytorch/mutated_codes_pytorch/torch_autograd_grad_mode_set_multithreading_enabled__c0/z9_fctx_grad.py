import torch as _fctx_T
def _fctx_mk(_fn):
    def _wrap(*_a, **_k):
        _t = _fn(*_a, **_k)
        try:
            if _fctx_T.is_tensor(_t) and _t.is_floating_point():
                return _t.clone().detach().requires_grad_(True)
        except Exception:
            pass
        return _t
    return _wrap
for _nm in ('tensor', 'randn', 'rand', 'zeros', 'ones', 'full', 'arange'):
    _f = getattr(_fctx_T, _nm, None)
    if _f is not None:
        try:
            setattr(_fctx_T, _nm, _fctx_mk(_f))
        except Exception:
            pass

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
_fctx_out = None
for _nm, _v in list(globals().items()):
    if _nm.startswith('_fctx'):
        continue
    try:
        if _fctx_T.is_tensor(_v) and _v.requires_grad and _v.grad_fn is not None:
            _fctx_out = _v
            break
    except Exception:
        pass
if _fctx_out is not None:
    try:
        _fctx_T.autograd.backward(_fctx_out)
    except Exception:
        pass
