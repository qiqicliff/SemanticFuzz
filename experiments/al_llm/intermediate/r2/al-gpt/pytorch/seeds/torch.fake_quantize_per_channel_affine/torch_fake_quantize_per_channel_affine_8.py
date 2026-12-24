import torch
torch.manual_seed(0)
input = torch.randn(2, 3, 4, 5, dtype=torch.float32)
scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
zero_point = torch.tensor([0, 1, 2], dtype=torch.int32)
axis = 1
quant_min, quant_max = -128, 127
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
print(result.dtype)
