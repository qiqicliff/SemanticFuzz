import torch

input_data = torch.tensor([
    [2.0, 4.0, 6.0],
    [8.0, 10.0, 12.0],
])
result = torch.var(
    input_data,
    dim=1,
    correction=1,
    keepdim=False,
)
expected = torch.tensor([4.0, 4.0])
assert result.shape == (2,)
assert result.ndim == 1
assert torch.allclose(result, expected)
print(result)
