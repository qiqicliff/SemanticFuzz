import torch
x = torch.tensor([[6.0, 2.0, 5.0], [4.0, 7.0, 1.0]], requires_grad=True)
result = torch.min(x)
assert result.item() == 1.0
assert result.ndim == 0
result.backward()
expected = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
assert torch.equal(x.grad, expected)
transposed = torch.tensor([[6.0, 2.0, 5.0], [4.0, 7.0, 1.0]]).t()
assert not transposed.is_contiguous()
assert torch.min(transposed).item() == 1.0
row_min = torch.min(transposed, dim=0, keepdim=True).values
assert row_min.shape == (1, 2)
print(result.item(), row_min.tolist())
