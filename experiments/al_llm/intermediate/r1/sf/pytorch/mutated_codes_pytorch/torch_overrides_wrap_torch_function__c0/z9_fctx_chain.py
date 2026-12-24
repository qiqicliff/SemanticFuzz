import torch as _fctx_T
import torch

def dummy_func(*args, **kwargs):
    return args[0]

wrapped_func = torch.overrides.wrap_torch_function(dummy_func, "add")
result = wrapped_func(torch.tensor([1.0]), torch.tensor([2.0]))
assert callable(wrapped_func)
assert isinstance(result, torch.Tensor)
assert result.shape == torch.tensor([1.0]).shape
assert result.dtype == torch.tensor([1.0]).dtype
for _nm, _v in list(globals().items()):
    if _nm.startswith('_fctx'):
        continue
    try:
        if _fctx_T.is_tensor(_v) and _v.numel() > 0:
            _t = _v.float().clone()
            _t1 = _fctx_T.sin(_t)
            _t2 = _fctx_T.tanh(_t1)
            _t3 = _fctx_T.clamp(_t2, -1, 1)
            _t4 = _fctx_T.exp(_t3)
            _t5 = _fctx_T.sigmoid(_t4)
            break
    except Exception:
        pass
