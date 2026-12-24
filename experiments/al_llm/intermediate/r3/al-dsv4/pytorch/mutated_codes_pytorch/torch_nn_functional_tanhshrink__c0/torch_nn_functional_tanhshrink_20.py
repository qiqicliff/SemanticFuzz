import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
output = F.tanhshrink(input_data)
print("Input:", input_data)
print("Output:", output)
print("Shape:", output.shape)
print("Dtype:", output.dtype)
