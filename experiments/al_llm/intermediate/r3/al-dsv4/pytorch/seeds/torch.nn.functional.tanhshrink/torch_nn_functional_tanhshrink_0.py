import torch
import torch.nn.functional as F
input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
output = F.tanhshrink(input_data)
print("input:", input_data)
print("output:", output)
print("shape:", output.shape)
print("min:", output.min())
print("max:", output.max())
print("dtype:", output.dtype)
print("done")
