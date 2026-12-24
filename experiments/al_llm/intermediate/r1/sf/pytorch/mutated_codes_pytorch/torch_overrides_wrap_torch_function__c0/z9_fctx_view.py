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
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
