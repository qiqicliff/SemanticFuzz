import torch

torch.autograd.grad_mode.set_multithreading_enabled(False)

x = torch.randn(4, 4, requires_grad=True)
for i in range(3):
    x.grad = None
    y = (x * (i + 1)).sum()
    y.backward()
    print("step", i, x.grad.sum().item())

torch.autograd.grad_mode.set_multithreading_enabled(True)

x.grad = None
z = (x ** 2).sum()
z.backward()
print("enabled final grad:", z.item())

torch.autograd.grad_mode.set_multithreading_enabled(False)

x.grad = None
for j in range(2):
    w = (x * (j + 2)).sum()
    w.backward()
    print("disabled step", j, x.grad.sum().item())

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
