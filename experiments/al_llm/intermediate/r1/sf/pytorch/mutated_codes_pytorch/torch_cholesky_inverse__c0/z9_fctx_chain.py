import torch as _fctx_T
import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
assert result.shape == L.shape
assert result.dtype == L.dtype
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

L_upper = torch.triu(torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32))
result_upper = torch.cholesky_inverse(L_upper, upper=True)
assert result_upper.shape == L_upper.shape
assert result_upper.dtype == L_upper.dtype
assert not torch.isnan(result_upper).any()
assert not torch.isinf(result_upper).any()

L_3d = torch.tensor([[[2.0, 0.0], [1.0, 2.0]], [[3.0, 0.0], [1.5, 2.0]]], dtype=torch.float32)
result_3d = torch.cholesky_inverse(L_3d)
assert result_3d.shape == L_3d.shape
assert result_3d.dtype == L_3d.dtype
assert not torch.isnan(result_3d).any()
assert not torch.isinf(result_3d).any()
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
