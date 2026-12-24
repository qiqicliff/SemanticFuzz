import torch

torch.manual_seed(1)
x = torch.randn(3, 3, requires_grad=True)
y = (x ** 2).sum()
torch.autograd.grad_mode.set_multithreading_enabled(True)
y.backward()
print(x.grad)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
y = (x ** 2).sum()
y.backward()
print(x.grad)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(True)
y = (x ** 2).sum()
y.backward()
print(x.grad)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
y = (x ** 2).sum()
y.backward()
print(x.grad)
torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
