import torch as _fctx_T
import torch

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
assert output_tensor.shape == input_tensor.shape
assert output_tensor.dtype == input_tensor.dtype
assert torch.all(output_tensor == torch.tensor([-1.0, 2.0, -3.5, 4.2]))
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
