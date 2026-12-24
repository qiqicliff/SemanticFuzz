import torch
torch.manual_seed(0)

x = torch.randn(4, 4, requires_grad=True)
y = x ** 3
z = y.sum()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    z.backward()

grad_x = x.grad.clone()
expected_grad_x = 3 * x ** 2

x.grad = None
w = torch.randn(4, 4, requires_grad=True)
v = w ** 2
loss = v.sum()

with torch.autograd.grad_mode.set_multithreading_enabled(False):
    loss.backward()

grad_w = w.grad.clone()
expected_grad_w = 2 * w

print(torch.allclose(grad_x, expected_grad_x))
print(torch.allclose(grad_w, expected_grad_w))
print(z.item())
print("done")
