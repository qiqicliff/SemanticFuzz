import torch
import torch.nn.functional as F
x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
y = F.softmax(x, dim=0, dtype=torch.float64)
print("Softmax result:")
print(y)
print("Column sums:", y.sum(dim=0))
assert torch.allclose(y.sum(dim=0), torch.ones(2, dtype=torch.float64))
assert y.dtype == torch.float64
print("Dtype:", y.dtype)
