import torch
input_data = torch.tensor([
    [1.0, float("nan"), 3.0],
    [4.0, 5.0, float("nan")]
])
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=False,
    dtype=torch.float32
)
expected = torch.tensor([2.0, 4.5])
assert result.shape == (2,)
assert torch.allclose(result, expected)
assert not torch.isnan(result).any()
print(result)
print(result.dtype)
print(result.tolist())
