import torch

torch.manual_seed(4)

def train_step(size):
    x = torch.randn(size, size, requires_grad=True)
    target = torch.randn(size, size)
    loss = ((x - target) ** 2).sum()
    torch.autograd.grad_mode.set_multithreading_enabled(True)
    try:
        loss.backward()
    finally:
        torch.autograd.grad_mode.set_multithreading_enabled(False)
    return x.grad

for size in [2, 4, 6]:
    grad = train_step(size)
    assert grad is not None
    print(grad.shape)
    print(float(grad.sum()))
    norm = grad.norm().item()
    print("norm:", norm)
    assert grad.shape == (size, size)
    assert norm > 0
    assert torch.isfinite(grad).all()

torch.autograd.grad_mode.set_multithreading_enabled(False)
print("done")
