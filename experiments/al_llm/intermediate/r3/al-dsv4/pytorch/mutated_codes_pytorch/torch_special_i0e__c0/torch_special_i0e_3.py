import torch
x = torch.tensor([0.5, 1.5, -2.0], requires_grad=True)
y = torch.special.i0e(x)
loss = y.sum()
loss.backward()
print("Output:", y)
print("Gradient:", x.grad)
print("Loss:", loss.item())
assert x.grad is not None
assert x.grad.shape == x.shape
print("Backward OK")
