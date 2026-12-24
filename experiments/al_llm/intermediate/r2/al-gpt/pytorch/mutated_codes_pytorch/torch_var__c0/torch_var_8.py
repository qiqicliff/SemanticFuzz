import torch

input_data = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
])
result = torch.var(
    input_data,
    dim=0,
    correction=1,
    keepdim=False,
)
expected = torch.tensor([4.5, 4.5, 4.5])
assert result.shape == (3,)
assert result.ndim == 1
assert torch.allclose(result, expected)
print(result)
