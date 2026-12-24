import torch as _fctx_T
with _fctx_T.amp.autocast(device_type='cpu', dtype=_fctx_T.bfloat16):
    import torch

    def dummy_func(*args, **kwargs):
        return args[0]

    wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
    result = wrapped_func(torch.tensor([1.0]), torch.tensor([2.0]))
    assert callable(wrapped_func)
    assert isinstance(result, torch.Tensor)
    assert result.shape == torch.tensor([1.0]).shape
    assert result.dtype == torch.tensor([1.0]).dtype
