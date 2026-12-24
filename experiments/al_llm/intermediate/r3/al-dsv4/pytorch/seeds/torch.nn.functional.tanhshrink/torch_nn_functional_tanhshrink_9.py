import torch
import torch.nn.functional as F

x = torch.linspace(-2.0, 2.0, 10, requires_grad=True)
y = F.tanhshrink(x)
y.sum().backward()
print(x.grad)
assert x.grad is not None
expected_grad = torch.tanh(x).pow(2)
assert torch.allclose(x.grad, expected_grad)
print("grad ok")
