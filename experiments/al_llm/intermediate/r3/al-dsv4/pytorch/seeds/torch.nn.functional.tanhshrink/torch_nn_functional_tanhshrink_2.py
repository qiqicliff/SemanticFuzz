import torch
import torch.nn.functional as F
input_data = torch.randn(2, 3, 4, dtype=torch.float64)
output = F.tanhshrink(input_data)
print("input shape:", input_data.shape)
print("output shape:", output.shape)
print("output dtype:", output.dtype)
print("first slice:", output[0, 0, :])
print("sum:", output.sum().item())
print("mean:", output.mean().item())
print("all finite:", torch.isfinite(output).all().item())
