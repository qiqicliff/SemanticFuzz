import torch
x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    z.backward()
print(x.grad)
x.grad = None
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    y = x ** 3
    z = y.sum()
    z.backward()
print(x.grad)
w = torch.randn(3, 3, requires_grad=True)
out = (w * x).sum()
out.backward()
print(w.grad)
torch.autograd.grad_mode.set_multithreading_enabled(True)
torch.autograd.grad_mode.set_multithreading_enabled(False)
a = torch.randn(2, 2, requires_grad=True)
b = a.sum()
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    b.backward()
print(a.grad)
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    b = (a * 2).sum()
    b.backward()
print(a.grad)
