import torch as _fctx_T
import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()

input_data_2d = torch.tensor([[float('nan'), float('nan')], [2.0, 4.0]])
result_2d = torch.nanmean(input_data_2d, dim=0, keepdim=True, dtype=torch.float64)
assert result_2d.shape == (1, 2)
assert result_2d.dtype == torch.float64

input_all_nan = torch.tensor([[float('nan'), float('nan')], [float('nan'), float('nan')]])
result_all_nan = torch.nanmean(input_all_nan, dim=1, keepdim=False)
assert torch.isnan(result_all_nan).all()

out_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == (2,)
assert out_tensor.dtype == torch.float32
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
