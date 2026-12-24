import torch
input_data = torch.tensor([
    [1.0, float("nan")],
    [3.0, 5.0]
])
out = torch.empty(2, dtype=torch.float64)
result = torch.nanmean(
    input_data,
    dim=1,
    keepdim=False,
    dtype=torch.float64,
    out=out
)
expected = torch.tensor([1.0, 4.0], dtype=torch.float64)
assert result is out
assert result.dtype == torch.float64
assert torch.allclose(result, expected)
print(result)
print(out)
print(result.tolist())
