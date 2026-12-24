import torch

torch.manual_seed(3)

def run_backward(mode):
    x = torch.randn(3, 3, requires_grad=True)
    y = (x ** 2).sum()
    torch.autograd.grad_mode.set_multithreading_enabled(mode)
    y.backward()
    grad = x.grad.clone()
    print(mode, grad.sum().item())
    return grad

g1 = run_backward(True)
g2 = run_backward(False)
g3 = run_backward(True)
g4 = run_backward(False)

assert g1.shape == g2.shape
assert g3.shape == g4.shape
print(g1.shape)
print(g2.shape)
print(g3.shape)
print(g4.shape)

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
torch.autograd.grad_mode.set_multithreading_enabled(False)
