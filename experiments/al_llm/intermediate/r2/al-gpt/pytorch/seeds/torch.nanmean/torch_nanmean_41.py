import torch
input_data = torch.tensor([[float("nan"), float("nan"), 6.0],
                           [2.0, float("nan"), 8.0]])
result = torch.nanmean(input_data, dim=1, keepdim=True, dtype=torch.float64)
expected = torch.tensor([[6.0], [5.0]], dtype=torch.float64)
assert torch.allclose(result, expected)
assert result.shape == (2, 1)
assert result.dtype == torch.float64
print(result)
print(result.shape)
print(result.dtype)
assert not torch.isnan(result[0, 0])
assert not torch.isnan(result[1, 0])
assert result[0, 0].item() == 6.0
assert result[1, 0].item() == 5.0
print("test_2_passed")
