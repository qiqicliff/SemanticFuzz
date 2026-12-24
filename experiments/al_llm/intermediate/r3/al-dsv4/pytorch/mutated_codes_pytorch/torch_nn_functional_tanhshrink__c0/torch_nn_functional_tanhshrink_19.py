import torch
import torch.nn.functional as F

x = torch.randn(2, 3, 4, requires_grad=True)
y = F.tanhshrink(x)
loss = y.sum()
loss.backward()
assert x.grad is not None
assert x.grad.shape == x.shape
print("grad shape:", x.grad.shape)
print("loss:", loss.item())
