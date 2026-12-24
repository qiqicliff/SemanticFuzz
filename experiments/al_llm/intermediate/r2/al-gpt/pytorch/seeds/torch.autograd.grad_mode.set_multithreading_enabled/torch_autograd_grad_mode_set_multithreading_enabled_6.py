import torch
import threading

x = torch.randn(3, 3, requires_grad=True)
loss = (x.exp() + x.square()).sum()

with torch.autograd.grad_mode.set_multithreading_enabled(False):
    loss.backward()
first_grad = x.grad.clone()

x.grad.zero_()
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    loss.backward()
second_grad = x.grad.clone()

print(torch.allclose(first_grad, second_grad))
print(first_grad.shape)
print(first_grad.dtype)

def independent():
    local = torch.randn(2, 2, requires_grad=True)
    objective = local.relu().sum()
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        objective.backward()
    print(local.grad is not None)

thread = threading.Thread(target=independent)
thread.start()
thread.join()
