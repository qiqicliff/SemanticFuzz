import torch

torch.autograd.grad_mode.set_multithreading_enabled(True)

x = torch.randn(5, requires_grad=True)
y = torch.sin(x).sum()
grads = torch.autograd.grad(y, x)
print("grad with multithreading:", grads[0].shape)

torch.autograd.grad_mode.set_multithreading_enabled(False)

x2 = torch.randn(5, requires_grad=True)
y2 = torch.cos(x2).sum()
grads2 = torch.autograd.grad(y2, x2)
print("grad without multithreading:", grads2[0].shape)

torch.autograd.grad_mode.set_multithreading_enabled(True)

x3 = torch.randn(5, requires_grad=True)
y3 = torch.exp(x3).sum()
grads3 = torch.autograd.grad(y3, x3)
print("grad enabled again:", grads3[0].shape)

torch.autograd.grad_mode.set_multithreading_enabled(False)

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
print("finished")
