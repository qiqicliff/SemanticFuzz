import torch as _fctx_T

def _fctx_main():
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

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
