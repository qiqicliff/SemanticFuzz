import torch as _fctx_T
def _fctx_main():
    import torch

    input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])
    result = torch.special.i0e(input_data)
    assert result.shape == input_data.shape
    assert result.dtype == input_data.dtype
    assert not torch.isnan(result).any()
    assert (result >= 0).all()

_fctx_main = _fctx_T.compile(_fctx_main)
_fctx_main()
