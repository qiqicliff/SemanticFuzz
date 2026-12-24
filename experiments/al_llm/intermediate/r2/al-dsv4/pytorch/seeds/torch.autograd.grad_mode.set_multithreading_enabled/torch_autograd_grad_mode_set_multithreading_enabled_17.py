import torch

torch.autograd.grad_mode.set_multithreading_enabled(False)

x = torch.randn(2, 2, requires_grad=True)
loss = (x ** 2).mean()
loss.backward()
print("disabled mean grad:", loss.item() > 0)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(True)
loss2 = (x * x).mean()
loss2.backward()
print("enabled mean grad:", x.grad is not None)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(False)
loss3 = (x ** 3).mean()
loss3.backward()
print("disabled again grad:", x.grad is not None)

x.grad = None
torch.autograd.grad_mode.set_multithreading_enabled(True)
loss4 = (x + 2).mean()
loss4.backward()
print("enabled again grad:", x.grad is not None)

torch.autograd.grad_mode.set_multithreading_enabled(False)
print("done")
