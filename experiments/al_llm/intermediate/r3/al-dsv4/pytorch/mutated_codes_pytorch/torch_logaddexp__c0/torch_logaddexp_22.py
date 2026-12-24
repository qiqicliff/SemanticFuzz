import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = torch.tensor([0.5, 1.5])
result = torch.logaddexp(x, y)
print(result)
loss = result.sum()
loss.backward()
print(x.grad)
print(y.grad)

out = torch.empty(2, 2)
torch.logaddexp(x.detach(), y.detach(), out=out)
print(out)
print(torch.allclose(out, result.detach()))

a = torch.tensor([-float('inf'), 0.0])
b = torch.tensor([0.0, -float('inf')])
r = torch.logaddexp(a, b)
print(r)
assert torch.equal(r, torch.tensor([0.0, 0.0]))

print("backward ok")
