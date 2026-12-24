import torch
x = torch.tensor([2.0, -1.0, -1.0, 4.0], requires_grad=True)
minimum = torch.min(x)
assert minimum.item() == -1.0
minimum.backward(torch.tensor(2.0))
expected = torch.tensor([0.0, 1.0, 1.0, 0.0])
assert torch.allclose(x.grad, expected)
assert torch.isclose(x.grad.sum(), torch.tensor(2.0))
assert torch.count_nonzero(x.grad).item() == 2
y = torch.min(torch.tensor([0.0, -3.0, 8.0]))
assert y.shape == torch.Size([])
assert y.item() == -3.0
print(minimum.item(), x.grad.tolist())
print(y.item())
