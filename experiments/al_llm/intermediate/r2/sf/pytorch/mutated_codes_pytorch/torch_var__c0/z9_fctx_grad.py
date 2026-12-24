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

    input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = torch.var(input_data, dim=0, correction=1, keepdim=False)
    assert result.shape == (3,)
    assert result.dtype == torch.float32
    assert not torch.isnan(result).any()
    assert (result >= 0).all()

    result_keepdim = torch.var(input_data, dim=0, correction=1, keepdim=True)
    assert result_keepdim.shape == (1, 3)

    result_all_dim = torch.var(input_data, correction=1)
    assert result_all_dim.shape == ()

    result_no_dim = torch.var(input_data, dim=None, correction=1)
    assert result_no_dim.shape == ()

    result_out = torch.empty(3)
    torch.var(input_data, dim=0, correction=1, keepdim=False, out=result_out)
    assert result_out.shape == (3,)
    assert result_out.dtype == torch.float32

    try:
        torch.var(input_data, dim=5)
        assert False, "Expected IndexError for out-of-bounds dim"
    except IndexError:
        pass

    try:
        torch.var(input_data, correction=-1)
        assert False, "Expected ValueError for negative correction"
    except ValueError:
        pass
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
