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

# BOUNDARY VALUE MUTATION: Insert edge-case values into inputs
input_data_boundary = torch.tensor([[float('inf'), float('-inf'), float('nan')], [float('nan'), 0, 1]])
result_boundary = torch.nanmean(input_data_boundary, dim=1, keepdim=False, dtype=torch.float32)
assert result_boundary.shape == (2,)
assert result_boundary.dtype == torch.float32

input_data_2d_boundary = torch.tensor([[float('nan'), float('nan')], [float('-inf'), float('inf')]])
result_2d_boundary = torch.nanmean(input_data_2d_boundary, dim=0, keepdim=True, dtype=torch.float64)
assert result_2d_boundary.shape == (1, 2)
assert result_2d_boundary.dtype == torch.float64

input_all_nan_boundary = torch.tensor([[float('nan'), float('nan')], [float('nan'), float('nan')]])
result_all_nan_boundary = torch.nanmean(input_all_nan_boundary, dim=1, keepdim=False)
assert torch.isnan(result_all_nan_boundary).all()

out_tensor_boundary = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_data_boundary, dim=1, keepdim=False, out=out_tensor_boundary)
assert out_tensor_boundary.shape == (2,)
assert out_tensor_boundary.dtype == torch.float32
