import torch
torch.manual_seed(2)
input = torch.randn(4, 2, 3, dtype=torch.float32)
scale = torch.tensor([0.05, 0.2], dtype=torch.float32)
zero_point = torch.tensor([10, 120], dtype=torch.int32)
axis = 1
quant_min, quant_max = 0, 255
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result.min().item())
print(result.max().item())
print(result.dtype)
