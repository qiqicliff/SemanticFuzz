import torch
import threading

def worker(use_multithreading):
    torch.autograd.grad_mode.set_multithreading_enabled(use_multithreading)
    x = torch.randn(2, 2, requires_grad=True)
    y = x ** 2
    z = y.sum()
    grad = torch.autograd.grad(z, x)[0]
    assert grad.shape == x.shape
    assert grad.dtype == x.dtype
    return grad

thread1 = threading.Thread(target=worker, args=(True,))
thread2 = threading.Thread(target=worker, args=(False,))

thread1.start()
thread2.start()
thread1.join()
thread2.join()

# Verify main thread behavior is unaffected
torch.autograd.grad_mode.set_multithreading_enabled(False)
x = torch.randn(2, 2, requires_grad=True)
y = x ** 2
z = y.sum()
grad = torch.autograd.grad(z, x)[0]
assert grad.shape == x.shape
assert grad.dtype == x.dtype