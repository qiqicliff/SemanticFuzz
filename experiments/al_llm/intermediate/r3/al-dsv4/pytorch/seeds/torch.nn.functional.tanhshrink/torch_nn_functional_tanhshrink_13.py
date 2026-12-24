import torch
import torch.nn.functional as F

x = torch.tensor([0.0, 1.0, -1.0, 3.0, -3.0], dtype=torch.float32)

y = F.tanhshrink(x)


print("x:", x)

print("tanhshrink(x):", y)
