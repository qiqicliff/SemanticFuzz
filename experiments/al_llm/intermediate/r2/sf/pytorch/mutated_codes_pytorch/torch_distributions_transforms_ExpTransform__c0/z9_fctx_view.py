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
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
