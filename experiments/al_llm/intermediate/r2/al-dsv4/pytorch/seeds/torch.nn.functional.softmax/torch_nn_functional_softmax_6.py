import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float64)
output = F.softmax(input_data, dim=0, dtype=torch.float64)
print("Input dtype:", input_data.dtype)
print("Output dtype:", output.dtype)
print("Output:", output)
col_sums = output.sum(dim=0)
print("Column sums:", col_sums)
print("All close:", torch.allclose(col_sums, torch.ones(3, dtype=torch.float64)))
print("Shape:", output.shape)
