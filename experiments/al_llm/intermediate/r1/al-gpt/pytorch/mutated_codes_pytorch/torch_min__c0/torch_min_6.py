import torch
x = torch.tensor([[2.0, -1.0, 4.0], [3.0, 5.0, -1.0]], requires_grad=True)
result = torch.min(x)
assert result.item() == -1.0
assert result.shape == torch.Size([])
result.backward()
expected = torch.tensor([[0.0, 0.5, 0.0], [0.0, 0.0, 0.5]])
assert torch.allclose(x.grad, expected)
assert torch.isclose(x.grad.sum(), torch.tensor(1.0))
assert torch.count_nonzero(x.grad).item() == 2
assert torch.min(x.detach()).item() == -1.0
print("matrix tie gradient test passed")
