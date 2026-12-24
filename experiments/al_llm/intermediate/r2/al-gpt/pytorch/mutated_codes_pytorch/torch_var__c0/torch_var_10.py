import torch

input_data = torch.tensor([
    [1.0, 3.0],
    [5.0, 7.0],
    [9.0, 11.0],
])
result = torch.var(
    input_data,
    dim=0,
    correction=0,
    keepdim=False,
)
expected = torch.tensor([10.6666667, 10.6666667])
assert result.shape == (2,)
assert result.ndim == 1
assert torch.allclose(result, expected, atol=1e-5)
print(result)
