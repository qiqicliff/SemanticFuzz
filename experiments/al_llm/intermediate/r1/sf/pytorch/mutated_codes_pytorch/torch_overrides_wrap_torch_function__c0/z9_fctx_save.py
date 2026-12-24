import torch as _fctx_T
import io as _fctx_io
_fctx_buf = _fctx_io.BytesIO()
try:
    _fctx_T.save(_fctx_T.tensor([1.0, 2.0]), _fctx_buf)
    _fctx_buf.seek(0)
    _fctx_T.load(_fctx_buf)
except Exception:
    pass
import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
result = wrapped_func(torch.tensor([1.0]), torch.tensor([2.0]))
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert result.shape == torch.tensor([1.0]).shape
assert result.dtype == torch.tensor([1.0]).dtype
