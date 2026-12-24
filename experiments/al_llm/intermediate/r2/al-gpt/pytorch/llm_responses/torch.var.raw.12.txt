import torch

input_data = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [7.0, 8.0, 9.0],
])
dim = 0
correction = 1
keepdim = False

result = torch.var(
    input=input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim,
)

expected = torch.tensor([9.0, 9.0, 9.0])
assert result.shape == (3,)
assert torch.allclose(result, expected)
