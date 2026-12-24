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

    input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])
    result = torch.special.i0e(input_data)
    assert result.shape == input_data.shape
    assert result.dtype == input_data.dtype
    assert not torch.isnan(result).any()
    assert (result >= 0).all()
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
