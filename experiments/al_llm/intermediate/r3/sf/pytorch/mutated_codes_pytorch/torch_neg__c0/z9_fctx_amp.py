import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch

    input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
    output_tensor = torch.neg(input_tensor)
    assert output_tensor.shape == input_tensor.shape
    assert output_tensor.dtype == input_tensor.dtype
    assert torch.all(output_tensor == torch.tensor([-1.0, 2.0, -3.5, 4.2]))
