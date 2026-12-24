import torch
x = torch.tensor([2.0, 1.0, 1.0, 3.0], requires_grad=True)
result = torch.min(x)
assert result.item() == 1.0
assert result.ndim == 0
result.backward()
expected = torch.tensor([0.0, 0.5, 0.5, 0.0])
assert torch.allclose(x.grad, expected)
assert torch.isclose(x.grad.sum(), torch.tensor(1.0))
again = torch.min(x.detach())
assert again.item() == result.item()
assert x.grad[1].item() == x.grad[2].item()
assert x.grad[0].item() == 0.0
print("tied minimum gradient test passed")
