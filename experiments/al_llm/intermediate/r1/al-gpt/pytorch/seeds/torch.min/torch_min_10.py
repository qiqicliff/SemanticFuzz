import torch
x = torch.tensor([[5.0, 2.0, 7.0], [3.0, 6.0, 4.0]], requires_grad=True)
value = torch.min(x)
assert value.item() == 2.0
value.backward()
expected = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
torch.testing.assert_close(x.grad, expected)
assert x.grad.shape == x.shape
assert x.grad.sum().item() == 1.0
assert x.grad[0, 1].item() == 1.0
assert x.grad[1, 0].item() == 0.0
assert value.ndim == 0
assert not x.grad.requires_grad
print("matrix minimum gradient passed")
