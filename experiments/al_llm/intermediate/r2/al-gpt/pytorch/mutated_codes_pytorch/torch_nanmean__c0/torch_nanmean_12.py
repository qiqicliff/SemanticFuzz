import torch

input_data = torch.tensor([[1.0, float("nan"), 3.0], [4.0, 5.0, float("nan")]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)

expected = torch.tensor([2.0, 4.5])
assert result.dtype == torch.float32
assert result.shape == torch.Size([2])
assert torch.allclose(result, expected, equal_nan=True)

row_values = result.tolist()
print("input shape:", tuple(input_data.shape))
print("result shape:", tuple(result.shape))
print("result dtype:", result.dtype)
print("result values:", row_values)
assert not torch.isnan(result).any()
assert result[0].item() == 2.0
assert result[1].item() == 4.5
print("test passed")
