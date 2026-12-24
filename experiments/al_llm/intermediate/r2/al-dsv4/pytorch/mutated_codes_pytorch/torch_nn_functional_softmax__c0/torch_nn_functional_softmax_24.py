import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
dim = 1
output = F.softmax(input_data, dim=dim)
print(output)
row_sums = output.sum(dim=dim)
print(row_sums)
assert torch.allclose(row_sums, torch.ones_like(row_sums))
print("OK")
