import torch
input_data = torch.tensor([
    [[1.0, float("nan")], [3.0, 5.0]],
    [[float("nan"), 7.0], [9.0, 11.0]]
])
result = torch.nanmean(
    input_data,
    dim=0,
    keepdim=True,
    dtype=torch.float64
)
expected = torch.tensor([[[1.0, 7.0], [6.0, 8.0]]], dtype=torch.float64)
assert result.shape == (1, 2, 2)
assert torch.allclose(result, expected, equal_nan=True)
assert result.dtype == torch.float64
print(result)
print(result.shape)
print(result.dtype)
