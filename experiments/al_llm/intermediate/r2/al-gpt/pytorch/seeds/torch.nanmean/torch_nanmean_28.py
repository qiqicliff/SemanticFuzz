import torch
input_data = torch.tensor([[1.0, float("nan"), 3.0],
                           [4.0, 5.0, float("nan")]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)
expected = torch.tensor([2.0, 4.5], dtype=torch.float32)
assert result.dtype == torch.float32
assert result.shape == torch.Size([2])
assert torch.allclose(result, expected)
assert not torch.isnan(result).any()
row_values = result.tolist()
assert row_values[0] == 2.0
assert row_values[1] == 4.5
print("input shape:", tuple(input_data.shape))
print("result:", result)
print("dtype:", result.dtype)
print("nanmean dim=1 passed")
