import torch
input_no_nan = torch.tensor([9223372036854775807, 9223372036854775807])
result_nanmean = torch.nanmean(input_no_nan, dim=1, keepdim=False, dtype=
    torch.float32)
result_mean = torch.mean(input_no_nan, dim=1, dtype=torch.float32)
assert result_nanmean.shape == result_mean.shape
assert result_nanmean.dtype == result_mean.dtype
assert torch.allclose(result_nanmean, result_mean)
input_with_nan = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float(
    'nan')]])
result = torch.nanmean(input_with_nan, dim=1, keepdim=False, dtype=torch.
    float32)
assert result.shape == torch.Size([2])
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
result_keepdim = torch.nanmean(input_with_nan, dim=1, keepdim=True, dtype=
    torch.float32)
assert result_keepdim.shape == torch.Size([2, 1])
out_tensor = torch.empty(2, dtype=torch.float32)
torch.nanmean(input_with_nan, dim=1, keepdim=False, out=out_tensor)
assert out_tensor.shape == torch.Size([2])
assert out_tensor.dtype == torch.float32
result_global = torch.nanmean(input_with_nan, dtype=torch.float32)
assert result_global.shape == torch.Size([])
assert not torch.isnan(result_global)
