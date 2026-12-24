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

    L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
    result = torch.cholesky_inverse(L)
    assert result.shape == L.shape
    assert result.dtype == L.dtype
    assert not torch.isnan(result).any()
    assert not torch.isinf(result).any()

    L_upper = torch.triu(torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32))
    result_upper = torch.cholesky_inverse(L_upper, upper=True)
    assert result_upper.shape == L_upper.shape
    assert result_upper.dtype == L_upper.dtype
    assert not torch.isnan(result_upper).any()
    assert not torch.isinf(result_upper).any()

    L_3d = torch.tensor([[[2.0, 0.0], [1.0, 2.0]], [[3.0, 0.0], [1.5, 2.0]]], dtype=torch.float32)
    result_3d = torch.cholesky_inverse(L_3d)
    assert result_3d.shape == L_3d.shape
    assert result_3d.dtype == L_3d.dtype
    assert not torch.isnan(result_3d).any()
    assert not torch.isinf(result_3d).any()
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
