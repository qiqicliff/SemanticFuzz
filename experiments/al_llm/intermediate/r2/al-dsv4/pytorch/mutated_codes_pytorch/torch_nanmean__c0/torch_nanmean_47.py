import torch

data = torch.tensor([[1.0, float('nan')], [3.0, 4.0]], dtype=torch.float32)
result = torch.nanmean(data, dtype=torch.float64)
assert result.dtype == torch.float64
assert torch.allclose(result, torch.tensor(8.0 / 3.0, dtype=torch.float64))
print("test3 global dtype:", result)

row_result = torch.nanmean(data, dim=1, dtype=torch.float64)
expected = torch.tensor([1.0, 3.5], dtype=torch.float64)
assert row_result.dtype == torch.float64
assert torch.allclose(row_result, expected)
print("test3 rows dtype:", row_result)

col_result = torch.nanmean(data, dim=0, keepdim=True, dtype=torch.float64)
expected_col = torch.tensor([[2.0, 4.0]], dtype=torch.float64)
assert col_result.shape == (1, 2)
assert torch.allclose(col_result, expected_col)
print("test3 cols keepdim:", col_result)
assert result.shape == ()
print("test3 done")
