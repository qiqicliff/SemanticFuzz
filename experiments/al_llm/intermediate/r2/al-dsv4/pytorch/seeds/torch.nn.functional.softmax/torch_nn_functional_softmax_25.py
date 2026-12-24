import torch
import torch.nn.functional as F

x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
dim = 0
y = F.softmax(x, dim=dim)
print(y)
col_sums = y.sum(dim=dim)
print(col_sums)
assert torch.allclose(col_sums, torch.ones_like(col_sums))
print("OK")
