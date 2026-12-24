import torch
input_data = torch.arange(1.0, 25.0).reshape(4, 6)
dim = 1
correction = 2
keepdim = True
result = torch.var(input_data,
                   dim=dim,
                   correction=correction,
                   keepdim=keepdim)
manual = input_data - input_data.mean(dim=dim, keepdim=True)
expected = (manual.square().sum(dim=dim, keepdim=True) /
            (input_data.size(dim) - correction))
print(result)
print(result.shape)
assert result.shape == (4, 1)
assert torch.allclose(result, expected)
assert result.size(1) == 1
assert result.size(0) == input_data.size(0)
assert keepdim
assert correction == 2
assert dim == 1
