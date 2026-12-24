import torch
input_data = torch.tensor([
    [float("nan"), 2.0, float("nan")],
    [float("nan"), float("nan"), float("nan")],
    [6.0, 8.0, 10.0]
])
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=False,
    dtype=torch.float32
)
expected = torch.tensor([2.0, float("nan"), 8.0])
assert result.shape == (3,)
assert torch.isnan(result[1])
assert torch.allclose(result[[0, 2]], expected[[0, 2]])
assert result.dtype == torch.float32
print(result)
print(result.shape)
print(result.dtype)
