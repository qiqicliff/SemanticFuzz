import torch as _fctx_T

def _fctx_main():
    import torch

    def dummy_func(*args, **kwargs):
        return args[0]

    wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
    result = wrapped_func(torch.tensor([1.0]), torch.tensor([2.0]))
    assert callable(wrapped_func)
    assert isinstance(result, torch.Tensor)
    assert result.shape == torch.tensor([1.0]).shape
    assert result.dtype == torch.tensor([1.0]).dtype

try:
    _fctx_gm = _fctx_T.fx.symbolic_trace(_fctx_main)
except Exception:
    _fctx_gm = None
if _fctx_gm is not None:
    try:
        _fctx_gm.forward()
    except Exception:
        pass
