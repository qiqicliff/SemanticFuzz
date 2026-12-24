import torch
import threading

def worker():
    x = torch.randn(3, 3, requires_grad=True)
    y = (x * x).sum()
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        y.backward()
    print("worker", x.grad is not None)

x = torch.randn(3, 3, requires_grad=True)
y = (x ** 2).sum()
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    y.backward()
print("main", x.grad is not None)
thread = threading.Thread(target=worker)
thread.start()
thread.join()
a = torch.randn(2, 2, requires_grad=True)
b = (a.sin() ** 2).sum()
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    b.backward()
print(a.grad.dtype)
print(torch.is_grad_enabled())
