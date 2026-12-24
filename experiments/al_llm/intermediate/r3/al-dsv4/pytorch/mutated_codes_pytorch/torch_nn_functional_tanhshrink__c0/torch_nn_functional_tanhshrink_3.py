import torch
import torch.nn.functional as F
scalar = torch.tensor(0.5, dtype=torch.float32)
output = F.tanhshrink(scalar)
print("scalar:", scalar)
print("output:", output)
print("scalar shape:", scalar.shape)
print("output shape:", output.shape)
print("manual:", (scalar - torch.tanh(scalar)).item())
print("item:", output.item())
print("requires_grad:", output.requires_grad)
