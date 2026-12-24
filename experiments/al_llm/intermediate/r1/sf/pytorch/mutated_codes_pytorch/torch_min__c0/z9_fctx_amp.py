import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch

    input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
    min_val, min_idx = torch.min(input_tensor, dim=0, keepdim=False)
    assert min_val.shape == ()
    assert min_idx.shape == ()
    assert min_val.dtype == torch.float32
    assert min_idx.dtype == torch.int64
    min_val.backward()
    assert input_tensor.grad is not None
    assert input_tensor.grad.shape == input_tensor.shape
