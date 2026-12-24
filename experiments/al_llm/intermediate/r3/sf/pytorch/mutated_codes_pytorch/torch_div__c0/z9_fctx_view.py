import torch as _fctx_T
import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

result_rounded = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result_rounded.shape == input_tensor.shape
assert result_rounded.dtype == torch.float32
assert not torch.isnan(result_rounded).any()
assert not torch.isinf(result_rounded).any()

out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=out_tensor)
assert out_tensor.shape == input_tensor.shape
assert out_tensor.dtype == torch.float32
assert torch.allclose(out_tensor, result, atol=1e-6)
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
