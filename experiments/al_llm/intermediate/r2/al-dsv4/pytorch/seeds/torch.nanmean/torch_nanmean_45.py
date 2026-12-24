import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
assert result.dtype == torch.float32
assert result.shape == (2,)
assert torch.allclose(result, expected)
print("test1 dim1 result:", result)

clean_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
mean_result = torch.nanmean(clean_data, dim=1)
mean_expected = torch.mean(clean_data, dim=1)
assert torch.allclose(mean_result, mean_expected)
print("test1 clean equals mean:", mean_result)

all_nan_row = torch.tensor([[float('nan'), float('nan')], [1.0, 2.0]])
row_result = torch.nanmean(all_nan_row, dim=1)
assert torch.isnan(row_result[0])
assert torch.equal(row_result[1:], torch.tensor([1.5]))
print("test1 nan row handled:", row_result)
