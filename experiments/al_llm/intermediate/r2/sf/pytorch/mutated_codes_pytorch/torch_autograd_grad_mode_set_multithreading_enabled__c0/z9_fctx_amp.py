import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch

    x = torch.randn(3, 3, requires_grad=True)
    y = x ** 2
    z = y.sum()

    torch.autograd.grad_mode.set_multithreading_enabled(True)
    z.backward()
    grad1 = x.grad.clone()

    torch.autograd.grad_mode.set_multithreading_enabled(False)
    x.grad.zero_()
    z.backward()
    grad2 = x.grad.clone()

    assert grad1.shape == grad2.shape
    assert grad1.dtype == grad2.dtype
    assert torch.allclose(grad1, grad2, atol=1e-6)
