import torch
import torch.nn.functional as F

input_data = torch.empty(0, 3, dtype=torch.float32)
output = F.tanhshrink(input_data)
print("Empty output:", output)
print("Shape:", output.shape)
print("Numel:", output.numel())
