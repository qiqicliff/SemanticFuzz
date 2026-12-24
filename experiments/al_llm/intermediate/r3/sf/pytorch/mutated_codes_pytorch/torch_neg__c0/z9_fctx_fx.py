import torch as _fctx_T

def _fctx_main():
    import torch

    input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
    output_tensor = torch.neg(input_tensor)
    assert output_tensor.shape == input_tensor.shape
    assert output_tensor.dtype == input_tensor.dtype
    assert torch.all(output_tensor == torch.tensor([-1.0, 2.0, -3.5, 4.2]))

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
