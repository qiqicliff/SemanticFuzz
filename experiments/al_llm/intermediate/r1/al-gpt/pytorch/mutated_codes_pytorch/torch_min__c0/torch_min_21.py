import torch
x = torch.tensor([1.0, 1.0, 3.0], requires_grad=True)
result = torch.min(x)
assert result.item() == 1.0
assert result.ndim == 0
result.backward()
expected = torch.tensor([0.5, 0.5, 0.0])
assert torch.equal(x.grad, expected)
z = torch.tensor([4.0, -2.0, -2.0, 8.0], requires_grad=True)
tied = torch.min(z)
assert tied.item() == -2.0
tied.backward()
assert torch.equal(z.grad, torch.tensor([0.0, 0.5, 0.5, 0.0]))
assert torch.count_nonzero(z.grad).item() == 2
