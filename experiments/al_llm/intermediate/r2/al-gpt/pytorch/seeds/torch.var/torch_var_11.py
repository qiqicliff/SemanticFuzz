import torch

input_data = torch.tensor([
    [1.0, 2.0, 4.0],
    [3.0, 6.0, 8.0],
])
output = torch.empty(3)
result = torch.var(
    input_data,
    dim=0,
    correction=1,
    keepdim=False,
    out=output,
)
expected = torch.tensor([2.0, 8.0, 8.0])
assert result is output
assert result.shape == (3,)
assert torch.allclose(result, expected)
print(result)
