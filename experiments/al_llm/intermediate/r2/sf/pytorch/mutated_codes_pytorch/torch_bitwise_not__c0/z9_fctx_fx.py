import torch as _fctx_T

def _fctx_main():
    import torch

    input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
    result = torch.bitwise_not(input_tensor)
    assert result.shape == input_tensor.shape
    assert result.dtype == input_tensor.dtype
    assert torch.all(result != input_tensor)

    out_tensor = torch.empty_like(input_tensor)
    torch.bitwise_not(input_tensor, out=out_tensor)
    assert torch.equal(result, out_tensor)

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
