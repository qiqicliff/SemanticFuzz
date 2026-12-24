import torch

torch.manual_seed(2)
x = torch.randn(4, 4, requires_grad=True)
modes = [True, False, True, False]

for mode in modes:
    x.grad = None
    y = (x ** 2).sum()
    torch.autograd.grad_mode.set_multithreading_enabled(mode)
    y.backward()
    print(mode, x.grad.mean().item())

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(True)
z = (x * 3).sum()
z.backward()
print(x.grad)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
w = (x * 4).sum()
w.backward()
print(x.grad)

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
torch.autograd.grad_mode.set_multithreading_enabled(False)
