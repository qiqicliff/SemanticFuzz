import torch as _fctx_T
import torch

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert torch.all(result != input_tensor)

out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(result, out_tensor)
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
