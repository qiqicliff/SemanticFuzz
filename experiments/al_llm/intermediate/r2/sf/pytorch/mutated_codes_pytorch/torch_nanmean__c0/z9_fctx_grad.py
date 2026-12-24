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

    input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
    result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
    assert result.shape == (2,)
    assert result.dtype == torch.float32
    assert not torch.isnan(result).any()

    input_data_2d = torch.tensor([[float('nan'), float('nan')], [2.0, 4.0]])
    result_2d = torch.nanmean(input_data_2d, dim=0, keepdim=True, dtype=torch.float64)
    assert result_2d.shape == (1, 2)
    assert result_2d.dtype == torch.float64

    input_all_nan = torch.tensor([[float('nan'), float('nan')], [float('nan'), float('nan')]])
    result_all_nan = torch.nanmean(input_all_nan, dim=1, keepdim=False)
    assert torch.isnan(result_all_nan).all()

    out_tensor = torch.empty(2, dtype=torch.float32)
    torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
    assert out_tensor.shape == (2,)
    assert out_tensor.dtype == torch.float32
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
