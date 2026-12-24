import torch

x = torch.tensor([0.5, 1.5, 2.5], requires_grad=True)
y = torch.tensor([1.0, 0.0, -1.0], requires_grad=True)
result = torch.logaddexp(x, y)
loss = result.sum()
loss.backward()
print("result:", result)
print("loss:", loss.item())
print("x.grad:", x.grad)
print("y.grad:", y.grad)

expected_x_grad = torch.exp(x) / (torch.exp(x) + torch.exp(y))
expected_y_grad = torch.exp(y) / (torch.exp(x) + torch.exp(y))
print("expected x.grad:", expected_x_grad)
print("expected y.grad:", expected_y_grad)
assert torch.allclose(x.grad, expected_x_grad)
assert torch.allclose(y.grad, expected_y_grad)

print("result shape:", result.shape)
print("requires_grad:", result.requires_grad)
print("gradient check passed")
print("done")
