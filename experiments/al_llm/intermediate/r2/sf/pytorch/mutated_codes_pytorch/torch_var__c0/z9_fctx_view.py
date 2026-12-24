import torch as _fctx_T
import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert (result >= 0).all()

result_keepdim = torch.var(input_data, dim=0, correction=1, keepdim=True)
assert result_keepdim.shape == (1, 3)

result_all_dim = torch.var(input_data, correction=1)
assert result_all_dim.shape == ()

result_no_dim = torch.var(input_data, dim=None, correction=1)
assert result_no_dim.shape == ()

result_out = torch.empty(3)
torch.var(input_data, dim=0, correction=1, keepdim=False, out=result_out)
assert result_out.shape == (3,)
assert result_out.dtype == torch.float32

try:
    torch.var(input_data, dim=5)
    assert False, "Expected IndexError for out-of-bounds dim"
except IndexError:
    pass

try:
    torch.var(input_data, correction=-1)
    assert False, "Expected ValueError for negative correction"
except ValueError:
    pass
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
