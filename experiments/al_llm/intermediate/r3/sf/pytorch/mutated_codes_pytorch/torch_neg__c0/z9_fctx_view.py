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
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
