import torch
import torch.nn.functional as F
x = torch.linspace(-2.0, 2.0, steps=5)
y = F.tanhshrink(x)
print("x:", x)
print("y:", y)
print("expected:", x - torch.tanh(x))
diff = (y - (x - torch.tanh(x))).abs().max()
print("max_diff:", diff.item())
print("numel:", y.numel())
print("ok")
