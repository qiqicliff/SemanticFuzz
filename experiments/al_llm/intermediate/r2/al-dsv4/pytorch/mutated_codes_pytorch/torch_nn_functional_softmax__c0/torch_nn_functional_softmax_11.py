import torch
import torch.nn.functional as F

input_data = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
output = F.softmax(input_data, dim=None)

print("Input:", input_data)
print("Output:", output)
print("Sum:", output.sum().item())

print("Shape:", output.shape)
