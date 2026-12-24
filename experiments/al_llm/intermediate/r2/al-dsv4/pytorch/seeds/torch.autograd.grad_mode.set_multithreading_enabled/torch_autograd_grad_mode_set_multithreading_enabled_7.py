import torch
torch.manual_seed(3)

x = torch.randn(4, requires_grad=True)
y = x.sum()

try:
    with torch.autograd.grad_mode.set_multithreading_enabled(True):
        y.backward()
        raise RuntimeError("boom")
except RuntimeError:
    pass

grad_x = x.grad.clone()
expected_x = torch.ones(4)

x.grad = None
z = torch.randn(4, requires_grad=True)
w = z.sum()

with torch.autograd.grad_mode.set_multithreading_enabled(False):
    w.backward()

grad_z = z.grad.clone()
expected_z = torch.ones(4)
print(torch.allclose(grad_x, expected_x))
print(torch.allclose(grad_z, expected_z))
print("exception-ok")
