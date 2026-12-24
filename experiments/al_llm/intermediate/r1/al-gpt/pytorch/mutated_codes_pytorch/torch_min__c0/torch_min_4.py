import torch
x = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
result = torch.min(x)
assert result.shape == torch.Size([])
assert result.item() == 1.0
result.backward()
expected = torch.tensor([0.0, 1.0, 0.0, 0.0])
assert torch.equal(x.grad, expected)
assert x.grad.sum().item() == 1.0
values = torch.tensor([-3.0, 2.0, 5.0])
assert torch.min(values).item() == -3.0
values = torch.tensor([7.0, 0.0, 4.0])
assert torch.min(values).item() == 0.0
print("unique minimum test passed")
