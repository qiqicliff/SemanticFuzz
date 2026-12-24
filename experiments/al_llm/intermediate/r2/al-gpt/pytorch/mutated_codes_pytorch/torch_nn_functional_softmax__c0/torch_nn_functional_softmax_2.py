import torch
import torch.nn.functional as F
x = torch.tensor([1.0, 2.0, 3.0])
y = F.softmax(x, dim=0)
assert torch.allclose(y.sum(), torch.tensor(1.0))
assert torch.argmax(y).item() == 2
assert torch.all((y >= 0) & (y <= 1))
print(y)
