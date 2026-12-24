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

    input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
    other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
    result = torch.div(input_tensor, other_tensor)
    assert result.shape == input_tensor.shape
    assert result.dtype == torch.float32
    assert not torch.isnan(result).any()
    assert not torch.isinf(result).any()

    result_rounded = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
    assert result_rounded.shape == input_tensor.shape
    assert result_rounded.dtype == torch.float32
    assert not torch.isnan(result_rounded).any()
    assert not torch.isinf(result_rounded).any()

    out_tensor = torch.empty_like(input_tensor)
    torch.div(input_tensor, other_tensor, out=out_tensor)
    assert out_tensor.shape == input_tensor.shape
    assert out_tensor.dtype == torch.float32
    assert torch.allclose(out_tensor, result, atol=1e-6)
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
