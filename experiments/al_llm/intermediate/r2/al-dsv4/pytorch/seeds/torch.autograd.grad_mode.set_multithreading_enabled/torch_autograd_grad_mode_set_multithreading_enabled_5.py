import torch
torch.manual_seed(1)

a = torch.randn(5, requires_grad=True)
b = a * 2
c = b.sum()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        c.backward()

grad_a = a.grad.clone()
expected_a = torch.full_like(a, 2.0)

a.grad = None
d = torch.randn(5, requires_grad=True)
e = d * 3
f = e.sum()

with torch.autograd.grad_mode.set_multithreading_enabled(True):
    f.backward()

grad_d = d.grad.clone()
expected_d = torch.full_like(d, 3.0)

print(torch.allclose(grad_a, expected_a))
print(torch.allclose(grad_d, expected_d))
print("nested-ok")
