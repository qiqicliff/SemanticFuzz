import torch

torch.autograd.grad_mode.set_multithreading_enabled(True)

x = torch.randn(3, 3, requires_grad=True)
y = (x ** 2).sum()
y.backward()
print("multithreaded backward grad:", x.grad is not None)

x.grad = None
z = (x * x).sum()
z.backward()
print("second backward grad:", x.grad is not None)

torch.autograd.grad_mode.set_multithreading_enabled(False)

x.grad = None
w = (x ** 3).sum()
w.backward()
print("single-threaded backward grad:", x.grad is not None)

x.grad = None
v = (x + 1).sum()
v.backward()
print("after disable another grad:", x.grad is not None)

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
