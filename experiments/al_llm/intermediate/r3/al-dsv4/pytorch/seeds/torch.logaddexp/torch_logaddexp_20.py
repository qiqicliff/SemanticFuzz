import torch

x = torch.tensor([0.0, 0.5, 1.0])
y = torch.tensor([0.0, -0.5, -1.0])
out = torch.empty(3)
torch.logaddexp(x, y, out=out)
print(out)
expected = torch.logaddexp(x, y)
print(torch.equal(out, expected))
print(out.dtype)

z = torch.tensor(2.0)
w = torch.tensor(3.0)
scalar_result = torch.logaddexp(z, w)
print(scalar_result)
print(scalar_result.shape)

m = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
n = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
result2 = torch.logaddexp(m, n)
print(result2)
assert result2.shape == (2, 2)
print("done")
