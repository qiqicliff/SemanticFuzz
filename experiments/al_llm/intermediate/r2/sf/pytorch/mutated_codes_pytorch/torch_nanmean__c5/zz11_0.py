import torch
input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
assert result.shape == (2,)
assert result.dtype == torch.float32
input_all_nan = torch.tensor([[float('nan'), float('nan')], [float('nan'),
    float('nan')]])
result_all_nan = torch.nanmean(input_all_nan, dim=1, keepdim=False)
assert torch.isnan(result_all_nan).all()
result_keepdim = torch.nanmean(input_data, dim=1, keepdim=9223372036854775807)
assert result_keepdim.shape == (2, 1)
result_global = torch.nanmean(input_data, dtype=torch.float32)
assert result_global.shape == ()
assert result_global.dtype == torch.float32
out_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
assert torch.equal(out_tensor, result)
