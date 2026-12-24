import torch
x = torch.tensor([2.0, 1.0, 3.0, 1.0], requires_grad=True)
value = torch.min(x)
assert value.item() == 1.0
value.backward()
expected = torch.tensor([0.0, 0.5, 0.0, 0.5])
torch.testing.assert_close(x.grad, expected)
assert x.grad.sum().item() == 1.0
assert x.grad[1].item() == 0.5
assert x.grad[3].item() == 0.5
assert x.grad[0].item() == 0.0
assert x.grad[2].item() == 0.0
assert value.ndim == 0
print("tied minimum gradient passed")
