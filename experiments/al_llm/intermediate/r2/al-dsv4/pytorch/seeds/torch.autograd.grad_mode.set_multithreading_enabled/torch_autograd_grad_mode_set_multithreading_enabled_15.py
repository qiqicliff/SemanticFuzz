import torch

torch.manual_seed(4)
x = torch.randn(2, 2, requires_grad=True)
modes = [True, False, True, False]
results = []

for mode in modes:
    x.grad = None
    y = (x ** 2).sum()
    torch.autograd.grad_mode.set_multithreading_enabled(mode)
    y.backward()
    results.append(x.grad.clone())

assert len(results) == 4
assert results[0].shape == results[1].shape
assert results[2].shape == results[3].shape
print(results[0])
print(results[1])
print(results[2])
print(results[3])
assert results[0].sum().item() == results[1].sum().item()
assert results[2].sum().item() == results[3].sum().item()
print(results[0].sum().item())

torch.autograd.grad_mode.set_multithreading_enabled(True)
print("done")
torch.autograd.grad_mode.set_multithreading_enabled(False)
