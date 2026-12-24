import torch

def check(x, y):
    result = torch.logaddexp(x, y)
    expected = torch.log(torch.exp(x) + torch.exp(y))
    assert torch.allclose(result, expected)
    return result

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])

r1 = check(x, y)
r2 = check(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0]))
r3 = check(torch.tensor([-1.0, -2.0]), torch.tensor([1.0, 2.0]))
r4 = check(torch.tensor([100.0]), torch.tensor([100.0]))

print(r1)
print(r2)
print(r3)
print(r4)
print(r1.dtype)
print(r1.shape)
print(r2.dtype)
