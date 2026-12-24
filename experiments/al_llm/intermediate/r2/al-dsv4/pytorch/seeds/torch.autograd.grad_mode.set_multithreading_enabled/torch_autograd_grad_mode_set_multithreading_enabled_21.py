import torch
import threading
x = torch.randn(4, 4, requires_grad=True)
def worker():
    y = (x * x).sum()
    with torch.autograd.grad_mode.set_multithreading_enabled(True):
        y.backward()
    print(x.grad)
thread = threading.Thread(target=worker)
thread.start()
thread.join()
x.grad = None
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    y = (x * x).sum()
    y.backward()
print(x.grad)
torch.autograd.grad_mode.set_multithreading_enabled(True)
torch.autograd.grad_mode.set_multithreading_enabled(False)
a = torch.randn(3, 3, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    a.mul(2).sum().backward()
print(a.grad)
torch.autograd.grad_mode.set_multithreading_enabled(False)
a.mul(3).sum().backward()
print(a.grad)
z = torch.randn(2, 2, requires_grad=True)
z.sum().backward()
print(z.grad)
