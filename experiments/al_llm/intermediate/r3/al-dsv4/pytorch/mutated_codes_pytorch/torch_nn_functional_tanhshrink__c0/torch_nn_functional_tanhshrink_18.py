import torch
import torch.nn.functional as F

x = torch.tensor([-5.0, -2.0, 0.0, 2.0, 5.0])
y = F.tanhshrink(x)
expected = x - torch.tanh(x)
assert torch.allclose(y, expected)
print("input:", x)
print("output:", y)
print("max abs diff:", torch.max(torch.abs(y - expected)).item())
print("done")
