import torch
import torch.nn.functional as F
x = torch.tensor([[1, 2, 3], [2, 3, 4]])
dtype = torch.float64
y = F.softmax(x, dim=1, dtype=dtype)
print("input:")
print(x)
print("output:")
print(y)
print("dtype:", y.dtype)
print("sums:", y.sum(dim=1))
