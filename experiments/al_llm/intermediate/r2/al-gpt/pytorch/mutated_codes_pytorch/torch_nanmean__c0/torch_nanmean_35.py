import torch
input_data = torch.tensor([
    [1.5, float("nan"), 4.5],
    [2.5, 6.5, float("nan")]
], dtype=torch.float64)
output = torch.empty(2, dtype=torch.float64)
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=False,
    dtype=torch.float64,
    out=output
)
expected = torch.tensor([3.0, 4.5], dtype=torch.float64)
assert result is output
assert output.shape == (2,)
assert torch.allclose(output, expected)
assert output.dtype == torch.float64
print(result)
print(result.shape)
print(result.dtype)
