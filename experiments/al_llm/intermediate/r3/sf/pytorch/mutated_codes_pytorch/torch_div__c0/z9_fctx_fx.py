import torch as _fctx_T

def _fctx_main():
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

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
