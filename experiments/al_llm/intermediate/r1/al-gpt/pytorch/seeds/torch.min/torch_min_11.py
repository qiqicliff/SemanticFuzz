import torch
x = torch.tensor([[-2.0, 0.0], [-2.0, 3.0], [1.0, -2.0]], requires_grad=True)
value = torch.min(x)
assert value.item() == -2.0
value.backward()
expected = torch.tensor([[1.0 / 3.0, 0.0], [1.0 / 3.0, 0.0], [0.0, 1.0 / 3.0]])
torch.testing.assert_close(x.grad, expected)
assert x.grad.shape == x.shape
assert x.grad.sum().item() == 1.0
assert x.grad[0, 0].item() == 1.0 / 3.0
assert x.grad[1, 0].item() == 1.0 / 3.0
assert x.grad[2, 1].item() == 1.0 / 3.0
assert value.ndim == 0
print("multiple tied minima gradient passed")
