import torch
input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
assert result.shape == (2,)
assert result.dtype == torch.float32
result_keepdim = torch.nanmean(input_data, dim=1, keepdim=
    9223372036854775807, dtype=torch.float32)
assert result_keepdim.shape == (2, 1)
assert result_keepdim.dtype == torch.float32
out_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == (2,)
assert out_tensor.dtype == torch.float32
input_nan = torch.tensor([float('nan'), float('nan')])
result_all_nan = torch.nanmean(input_nan, dim=0)
assert torch.isnan(result_all_nan).all()
input_empty = torch.tensor([])
result_empty = torch.nanmean(input_empty, dim=0)
assert torch.isnan(result_empty).all()
