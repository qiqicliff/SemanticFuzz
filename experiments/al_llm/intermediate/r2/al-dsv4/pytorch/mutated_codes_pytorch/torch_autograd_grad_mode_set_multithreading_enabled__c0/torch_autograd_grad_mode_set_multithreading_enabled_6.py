import torch
import threading

torch.manual_seed(2)
result = {}

def worker():
    x = torch.randn(3, 3, requires_grad=True)
    y = x * 4
    z = y.sum()
    with torch.autograd.grad_mode.set_multithreading_enabled(True):
        z.backward()
    result["x_grad"] = x.grad.clone()

t = threading.Thread(target=worker)
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    a = torch.randn(3, 3, requires_grad=True)
    b = a * 5
    c = b.sum()
    c.backward()
    t.start()
    t.join()

expected_x = torch.full_like(result["x_grad"], 4.0)
expected_a = torch.full_like(a.grad, 5.0)
print(torch.allclose(result["x_grad"], expected_x))
print(torch.allclose(a.grad, expected_a))
print("thread-local-ok")
