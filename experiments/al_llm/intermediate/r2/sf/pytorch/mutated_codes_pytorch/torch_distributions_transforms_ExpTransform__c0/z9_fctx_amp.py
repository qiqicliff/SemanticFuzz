import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch
    from torch.distributions.transforms import ExpTransform

    x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
    transform = ExpTransform(cache_size=1)
    y = transform(x)
    log_abs_jacobian = transform.log_abs_det_jacobian(x, y)

    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert torch.all(y > 0)
    assert log_abs_jacobian.shape == x.shape
    assert log_abs_jacobian.dtype == x.dtype
    assert torch.allclose(transform.inverse(y), x, atol=1e-6)
