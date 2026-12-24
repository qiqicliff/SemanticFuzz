import torch

torch.manual_seed(3)
def make_tensor():
    return torch.randn(5, 5, requires_grad=True)

def compute_loss(t):
    return (t * t).mean()

x = make_tensor()
y = make_tensor()
torch.autograd.grad_mode.set_multithreading_enabled(True)
loss_x = compute_loss(x)
loss_y = compute_loss(y)
loss_x.backward()
loss_y.backward()
torch.autograd.grad_mode.set_multithreading_enabled(False)

print(x.grad)
print(y.grad)
a = make_tensor()
b = make_tensor()
torch.autograd.grad_mode.set_multithreading_enabled(True)
loss_ab = compute_loss(a) + compute_loss(b)
ga, gb = torch.autograd.grad(loss_ab, [a, b])
torch.autograd.grad_mode.set_multithreading_enabled(False)
print(ga)
print(gb)
