import torch
input_data = torch.tensor([[1.0, 3.0],
                           [5.0, 7.0],
                           [9.0, 11.0],
                           [13.0, 15.0]])
output = torch.empty(2)
dim = 0
correction = 1
keepdim = False
returned = torch.var(input_data,
                     dim=dim,
                     correction=correction,
                     keepdim=keepdim,
                     out=output)
expected = torch.tensor([20.0, 20.0])
print(returned)
print(output)
assert returned is output
assert output.shape == (2,)
assert torch.allclose(output, expected)
assert torch.equal(returned, output)
assert not keepdim
assert dim == 0
assert correction == 1
