import torch as _fctx_T
import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
output = F.tanhshrink(input_data)
assert output.shape == input_data.shape
assert output.dtype == input_data.dtype
assert not torch.isnan(output).any()
assert (output >= -2.0).all() and (output <= 2.0).all()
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
