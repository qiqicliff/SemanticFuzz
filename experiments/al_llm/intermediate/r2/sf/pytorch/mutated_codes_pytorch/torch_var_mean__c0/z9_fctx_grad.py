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

    input_data = torch.randn(3, 4, 5, dtype=torch.float32)
    var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)
    assert var.ndim == 0 and mean.ndim == 0
    assert var.dtype == torch.float32 and mean.dtype == torch.float32

    var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
    assert var.shape == (3, 1, 5) and mean.shape == (3, 1, 5)
    assert var.dtype == torch.float32 and mean.dtype == torch.float32

    var, mean = torch.var_mean(input_data, dim=(0, 2), correction=0, keepdim=False)
    assert var.shape == (4,) and mean.shape == (4,)
    assert var.dtype == torch.float32 and mean.dtype == torch.float32

    out_var = torch.empty(4, dtype=torch.float32)
    out_mean = torch.empty(4, dtype=torch.float32)
    torch.var_mean(input_data, dim=1, correction=1, keepdim=False, out=(out_var, out_mean))
    assert out_var.shape == (3, 5) and out_mean.shape == (3, 5)
    assert out_var.dtype == torch.float32 and out_mean.dtype == torch.float32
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
