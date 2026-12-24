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

    x = torch.tensor([1.0, 2.0, 3.0])
    y = torch.tensor([2.0, 3.0, 4.0])
    result = torch.logaddexp(x, y)
    assert result.shape == x.shape
    assert result.dtype == x.dtype
    assert not torch.isnan(result).any()
    assert not torch.isinf(result).any()

    out_tensor = torch.empty_like(x)
    torch.logaddexp(x, y, out=out_tensor)
    assert torch.equal(result, out_tensor)

    x_inf = torch.tensor([float('inf'), 1.0, -float('inf')])
    y_inf = torch.tensor([1.0, float('inf'), float('inf')])
    result_inf = torch.logaddexp(x_inf, y_inf)
    assert torch.isinf(result_inf).sum() == 1
    assert result_inf[0] == float('inf')
    assert result_inf[1] == float('inf')
    assert not torch.isnan(result_inf[2])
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
