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
            _w = _v.clone()
            _w2 = _w.reshape(-1)
            _w3 = _w2.reshape(_w.shape)
            _w4 = _w.transpose(0, 1) if _w.dim() > 1 else _w
            _w5 = _w4.contiguous()
            _w6 = _w5.flatten()
            break
    except Exception:
        pass
