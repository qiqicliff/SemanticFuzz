import torch
input = torch.randn(3, 2, 4, 5, dtype=torch.float32)
scale = torch.tensor([0.05, 0.1, 0.15], dtype=torch.float32)
zero_point = torch.zeros(3, dtype=torch.int32)
axis = 0
quant_min = 0
quant_max = 255
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
print(result.dtype)
