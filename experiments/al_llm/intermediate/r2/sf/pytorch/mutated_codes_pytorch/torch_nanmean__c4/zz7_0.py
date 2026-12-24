import torch
input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
result_keepdim = torch.nanmean(input_data, dim=1, keepdim=
    9223372036854775807, dtype=torch.float32)
assert result_keepdim.shape == (2, 1)
assert result_keepdim.dtype == torch.float32
output_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_data, dim=1, keepdim=False, out=output_tensor)
assert output_tensor.shape == (2,)
assert output_tensor.dtype == torch.float32
input_empty = torch.tensor([float('nan'), float('nan')])
result_empty = torch.nanmean(input_empty, dim=0)
assert torch.isnan(result_empty)
input_2d_nan = torch.tensor([[float('nan'), float('nan')], [float('nan'),
    float('nan')]])
result_all_nan = torch.nanmean(input_2d_nan, dim=1)
assert torch.isnan(result_all_nan).all()
