import torch
x = torch.tensor([4.0, -2.0, 9.0, -2.0, 5.0], dtype=torch.float64, requires_grad=True)
result = torch.min(x)
assert result.dtype == torch.float64
assert result.item() == -2.0
result.backward()
expected = torch.tensor([0.0, 0.5, 0.0, 0.5, 0.0], dtype=torch.float64)
assert torch.equal(x.grad, expected)
batched = torch.tensor([[8.0, 3.0, 6.0], [2.0, 7.0, 4.0]])
flattened_min = torch.min(batched.reshape(-1))
assert flattened_min.item() == 2.0
assert torch.min(batched).item() == 2.0
assert torch.min(batched, dim=1).values.tolist() == [3.0, 2.0]
print(result.item(), x.grad.tolist())
