import torch
import torch.nn.functional as F

x = torch.tensor([0.0, 1.0, -2.0], requires_grad=True)
y = F.tanhshrink(x)
grad = torch.ones_like(y)
y.backward(grad)
print("y:", y)
print("grad:", x.grad)
