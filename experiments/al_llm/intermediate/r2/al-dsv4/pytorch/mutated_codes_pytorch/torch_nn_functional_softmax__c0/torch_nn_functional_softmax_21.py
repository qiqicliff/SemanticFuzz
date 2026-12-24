import torch
import torch.nn.functional as F
x = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
dim = 2
y = F.softmax(x, dim=dim)
print("input:")
print(x)
print("output:")
print(y)
print("sums:", y.sum(dim=dim))
print("shape:", y.shape)
