import torch
input_data = torch.tensor([[1.0, 2.0, 3.0],
                           [4.0, 5.0, 6.0]])
dim = 0
correction = 1
keepdim = False
result = torch.var(input_data,
                   dim=dim,
                   correction=correction,
                   keepdim=keepdim)
expected = torch.tensor([4.5, 4.5, 4.5])
print(result)
print(result.shape)
assert result.shape == (3,)
assert torch.allclose(result, expected)
assert result.dtype == input_data.dtype
assert not keepdim
assert dim == 0
assert correction == 1
