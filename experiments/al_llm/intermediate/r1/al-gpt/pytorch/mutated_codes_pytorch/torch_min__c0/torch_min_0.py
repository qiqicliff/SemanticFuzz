import torch
x = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
result = torch.min(x)
assert result.shape == torch.Size([])
assert result.item() == 1.0
result.backward()
expected = torch.tensor([0.0, 1.0, 0.0, 0.0])
assert torch.equal(x.grad, expected)
matrix = torch.tensor([[5.0, 2.0], [7.0, 3.0]])
assert torch.min(matrix).item() == 2.0
values = torch.min(matrix, dim=1, keepdim=True).values
assert values.shape == (2, 1)
assert torch.equal(values.flatten(), torch.tensor([2.0, 3.0]))
print(result.item(), values.tolist())
