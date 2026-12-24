import torch as _fctx_T
import torch

input_data = torch.randn(3, 4, 5, dtype=torch.float32)
var, mean = torch.var_mean(input_data, dim=None, correction=1, keepdim=False)
assert var.ndim == 0 and mean.ndim == 0
assert var.dtype == torch.float32 and mean.dtype == torch.float32

var, mean = torch.var_mean(input_data, dim=1, correction=1, keepdim=True)
assert var.shape == (3, 1, 5) and mean.shape == (3, 1, 5)
assert var.dtype == torch.float32 and mean.dtype == torch.float32

var, mean = torch.var_mean(input_data, dim=(0, 2), correction=0, keepdim=False)
assert var.shape == (4,) and mean.shape == (4,)
assert var.dtype == torch.float32 and mean.dtype == torch.float32

out_var = torch.empty(4, dtype=torch.float32)
out_mean = torch.empty(4, dtype=torch.float32)
torch.var_mean(input_data, dim=1, correction=1, keepdim=False, out=(out_var, out_mean))
assert out_var.shape == (3, 5) and out_mean.shape == (3, 5)
assert out_var.dtype == torch.float32 and out_mean.dtype == torch.float32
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
