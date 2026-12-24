import torch

torch.manual_seed(2)

def compute_grads(size):
    a = torch.randn(size, size, requires_grad=True)
    b = torch.randn(size, size, requires_grad=True)
    c = torch.sin(a) + torch.cos(b)
    d = (c ** 2).sum()
    e = d / size
    torch.autograd.grad_mode.set_multithreading_enabled(True)
    grads = torch.autograd.grad(e, [a, b], create_graph=False)
    torch.autograd.grad_mode.set_multithreading_enabled(False)
    return grads

for size in [2, 3]:
    g1, g2 = compute_grads(size)
    print("grad shapes:", g1.shape, g2.shape)
    print("grad sums:", float(g1.sum()), float(g2.sum()))
    assert g1.shape == (size, size)
    assert g2.shape == (size, size)
    norm1 = g1.norm().item()
    norm2 = g2.norm().item()
    print("norms:", norm1, norm2)
    assert norm1 >= 0
    assert norm2 >= 0

torch.autograd.grad_mode.set_multithreading_enabled(False)
print("done")
