import torch as _fctx_T
def _fctx_main():
    import torch
    import torch.nn.functional as F

    input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
    output = F.tanhshrink(input_data)
    assert output.shape == input_data.shape
    assert output.dtype == input_data.dtype
    assert not torch.isnan(output).any()
    assert (output >= -2.0).all() and (output <= 2.0).all()

_fctx_main = _fctx_T.compile(_fctx_main)
_fctx_main()
