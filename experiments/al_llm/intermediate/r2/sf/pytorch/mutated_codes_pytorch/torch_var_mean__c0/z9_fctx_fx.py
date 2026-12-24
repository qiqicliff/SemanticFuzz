import torch as _fctx_T

def _fctx_main():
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

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
