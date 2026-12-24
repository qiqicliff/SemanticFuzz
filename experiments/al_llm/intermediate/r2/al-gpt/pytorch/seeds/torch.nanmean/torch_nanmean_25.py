import torch
values = torch.tensor([[float("nan"), 2.0, 4.0],
                       [float("nan"), float("nan"), 6.0],
                       [float("nan"), float("nan"), float("nan")]])
column_result = torch.nanmean(values, dim=0, keepdim=True)
assert column_result.shape == (1, 3)
assert torch.allclose(column_result[0, :2], torch.tensor([2.0, 4.0]))
assert torch.isnan(column_result[0, 2])
row_result = torch.nanmean(values, dim=1, keepdim=True)
assert row_result.shape == (3, 1)
assert torch.allclose(row_result[:2, 0], torch.tensor([3.0, 6.0]))
assert torch.isnan(row_result[2, 0])
total_result = torch.nanmean(values)
assert torch.allclose(total_result, torch.tensor(4.0))
assert total_result.ndim == 0
print(column_result)
print(row_result)
print(total_result)
