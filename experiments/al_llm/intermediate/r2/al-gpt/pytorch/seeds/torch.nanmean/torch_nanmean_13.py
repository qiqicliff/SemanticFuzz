import torch

input_data = torch.tensor([
    [[1.0, float("nan")], [3.0, 5.0]],
    [[float("nan"), 7.0], [9.0, 11.0]]
])
result = torch.nanmean(input_data, dim=2, keepdim=True, dtype=torch.float64)

expected = torch.tensor([[[1.0], [4.0]], [[7.0], [10.0]]], dtype=torch.float64)
assert result.dtype == torch.float64
assert result.shape == torch.Size([2, 2, 1])
assert torch.allclose(result, expected, equal_nan=True)

print("input shape:", tuple(input_data.shape))
print("result shape:", tuple(result.shape))
print("result dtype:", result.dtype)
print("result values:", result)
assert result.ndim == input_data.ndim
assert result.size(-1) == 1
print("test passed")
