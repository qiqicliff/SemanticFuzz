import torch

def compute_grad(mode):
    torch.autograd.grad_mode.set_multithreading_enabled(mode)
    x = torch.randn(5, 5, requires_grad=True)
    y = x.pow(2).sum()
    y.backward()
    return x.grad.clone()

modes = [True, False, True, False]
grads = []
for mode in modes:
    grad = compute_grad(mode)
    grads.append(grad)
    print("mode", mode, "grad norm", grad.norm().item())

for i, grad in enumerate(grads):
    assert torch.isfinite(grad).all()
    print("grad", i, "ok")

for i in range(5):
    torch.autograd.grad_mode.set_multithreading_enabled(i % 2 == 0)

torch.autograd.grad_mode.set_multithreading_enabled(True)
x = torch.randn(3, 3, requires_grad=True)
y = x.sin().sum()
y.backward()
print("final grad:", x.grad)

torch.autograd.grad_mode.set_multithreading_enabled(False)
print("done")
