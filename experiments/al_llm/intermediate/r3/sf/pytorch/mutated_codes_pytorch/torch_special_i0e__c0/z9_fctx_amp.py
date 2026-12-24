import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch

    input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])
    result = torch.special.i0e(input_data)
    assert result.shape == input_data.shape
    assert result.dtype == input_data.dtype
    assert not torch.isnan(result).any()
    assert (result >= 0).all()
