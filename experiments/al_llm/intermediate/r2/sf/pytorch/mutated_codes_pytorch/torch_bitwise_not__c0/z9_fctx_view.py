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
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
