import torch as _fctx_T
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
