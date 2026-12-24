import torch
input_data = torch.tensor([[2.0, 4.0],
                           [float("nan"), 8.0],
                           [6.0, float("nan")]])
result = torch.nanmean(input_data, dim=0, keepdim=True,
                       dtype=torch.float64)
expected = torch.tensor([[4.0, 6.0]], dtype=torch.float64)
assert torch.allclose(result, expected)
assert result.shape == (1, 2)
assert result.dtype == torch.float64
assert result.size(0) == 1
assert result.size(1) == input_data.size(1)
assert not torch.isnan(result).any()
print(result)
print(result.shape)
print("test_2_passed")
