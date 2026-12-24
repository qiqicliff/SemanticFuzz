import torch
x = torch.randn(5, requires_grad=True)
y = x ** 2
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    grad = torch.autograd.grad(y.sum(), x)[0]
print(grad)
x.grad = None
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    grad = torch.autograd.grad((x ** 3).sum(), x)[0]
print(grad)
torch.autograd.grad_mode.set_multithreading_enabled(True)
torch.autograd.grad_mode.set_multithreading_enabled(False)
a = torch.randn(3, 3, requires_grad=True)
b = a ** 2
c = b.sum()
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    c.backward()
print(a.grad)
a.grad = None
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    (a * 2).sum().backward()
print(a.grad)
z = torch.randn(2, 2, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    z.sum().backward()
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    z.mul(3).sum().backward()
print(z.grad)
