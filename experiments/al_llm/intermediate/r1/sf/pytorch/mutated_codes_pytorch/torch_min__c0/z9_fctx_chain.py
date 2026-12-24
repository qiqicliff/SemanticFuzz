import torch as _fctx_T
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
