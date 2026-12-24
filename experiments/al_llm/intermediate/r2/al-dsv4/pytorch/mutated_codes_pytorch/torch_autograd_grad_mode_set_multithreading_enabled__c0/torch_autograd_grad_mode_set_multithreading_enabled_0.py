import torch

def check_grad():
    x = torch.randn(4, 4, requires_grad=True)
    y = x.pow(2).sum()
    y.backward()
    return x.grad

torch.autograd.grad_mode.set_multithreading_enabled(True)
g1 = check_grad()
print("multithreaded:", g1)

torch.autograd.grad_mode.set_multithreading_enabled(False)
g2 = check_grad()
print("single-threaded:", g2)

print(torch.allclose(g1, g2))

assert g1 is not None
assert g2 is not None
print("g1 shape:", g1.shape)
print("g2 shape:", g2.shape)

torch.autograd.grad_mode.set_multithreading_enabled(True)
g3 = check_grad()
print("multithreaded again:", g3)
