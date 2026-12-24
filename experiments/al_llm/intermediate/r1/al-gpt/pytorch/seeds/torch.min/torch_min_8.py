import torch
x = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
value = torch.min(x)
assert value.item() == 1.0
value.backward()
expected = torch.tensor([0.0, 1.0, 0.0, 0.0])
torch.testing.assert_close(x.grad, expected)
assert x.grad.sum().item() == 1.0
assert x.grad[1].item() == 1.0
assert torch.count_nonzero(x.grad).item() == 1
assert value.ndim == 0
assert x.grad.shape == x.shape
assert not x.grad.requires_grad
print("unique minimum gradient passed")
