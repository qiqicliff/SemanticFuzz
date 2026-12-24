import torch
import torch.nn.functional as F

input_data = torch.tensor([[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]], dtype=torch.float32)
output = F.softmax(input_data, dim=2, dtype=torch.float64)

print("Output dtype:", output.dtype)
print("Output shape:", output.shape)
print("Slice sums:", output.sum(dim=2))

print("First slice:", output[0, 0])
