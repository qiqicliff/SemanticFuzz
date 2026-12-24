import torch
import torch.nn.functional as F
x = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
dim = 0
y = F.softmax(x, dim=dim)
print("input:")
print(x)
print("output:")
print(y)
print("column sums:", y.sum(dim=dim))
print("shape:", y.shape)
