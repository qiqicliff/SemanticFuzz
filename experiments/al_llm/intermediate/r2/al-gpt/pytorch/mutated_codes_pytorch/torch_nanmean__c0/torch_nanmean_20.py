import torch
input_data = torch.tensor([[1.0, float("nan"), 3.0],
                           [4.0, 5.0, float("nan")]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
assert result.dtype == torch.float32
assert result.shape == (2,)
assert torch.allclose(result, expected)
assert not torch.isnan(result).any()
column_result = torch.nanmean(input_data, dim=0)
column_expected = torch.tensor([2.5, 5.0, 3.0])
assert torch.allclose(column_result, column_expected)
assert column_result.shape == (3,)
scalar_result = torch.nanmean(input_data)
assert torch.isclose(scalar_result, torch.tensor(13.0 / 4.0))
print("basic nanmean test passed")
print(result)
print(column_result)
