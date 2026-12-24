import torch
base = torch.tensor([5.0, 1.0, 4.0, 2.0], requires_grad=True)
view = base[::2]
result = torch.min(torch.cat((view, base[1:2])))
assert result.item() == 1.0
result.backward()
expected = torch.tensor([0.0, 1.0, 0.0, 0.0])
assert torch.equal(base.grad, expected)
assert base.grad.shape == base.shape
x = torch.tensor([[8.0, 6.0], [3.0, 9.0]])
assert torch.min(x).item() == 3.0
assert torch.min(x.flatten()).item() == 3.0
print("view and flatten minimum test passed")
