import torch
input_data = torch.tensor([[2.0, 4.0, 6.0],
                           [8.0, 10.0, 12.0],
                           [14.0, 16.0, 18.0]])
dim = 1
correction = 0
keepdim = True
result = torch.var(input_data,
                   dim=dim,
                   correction=correction,
                   keepdim=keepdim)
expected = torch.tensor([[8.0 / 3.0],
                         [8.0 / 3.0],
                         [8.0 / 3.0]])
print(result)
print(result.shape)
assert result.shape == (3, 1)
assert torch.allclose(result, expected)
assert result.size(dim) == 1
assert keepdim is True
assert correction == 0
