import torch
from torch.autograd.grad_mode import set_multithreading_enabled

torch.manual_seed(9)
x = torch.randn(6, requires_grad=True)
weights = torch.arange(1.0, 7.0)
outputs = []
gradients = []
for mode in (True, False, True, False):
    with set_multithreading_enabled(mode):
        value = ((x * weights).tanh() + x.pow(4)).sum()
        gradient = torch.autograd.grad(value, x, retain_graph=True)[0]
    outputs.append(value.detach())
    gradients.append(gradient.detach())
assert torch.allclose(outputs[0], outputs[2])
assert torch.allclose(outputs[1], outputs[3])
assert torch.allclose(gradients[0], gradients[2])
assert torch.allclose(gradients[1], gradients[3])
assert torch.allclose(gradients[0], gradients[1])
assert all(torch.isfinite(item).all() for item in gradients)
print(outputs)
print(gradients[0])
print(gradients[1])
print(gradients[0].norm().item())
print("repeated mode switching passed")
