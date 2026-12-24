import torch
input_data = torch.tensor([
    [float("nan"), 2.0, 6.0],
    [4.0, float("nan"), 8.0]
])
result = torch.nanmean(
    input_data,
    dim=0,
    keepdim=True
)
expected = torch.tensor([[4.0, 2.0, 7.0]])
assert result.shape == (1, 3)
assert torch.allclose(result, expected)
assert torch.equal(torch.isnan(result), torch.tensor([[False, False, False]]))
print(result)
print(result.shape)
print(result.tolist())
