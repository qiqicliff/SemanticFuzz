import torch
input = torch.randn(2, 3, 4, 5, dtype=torch.float32)
scale = torch.tensor([0.2, 0.4, 0.6, 0.8], dtype=torch.float32)
zero_point = torch.tensor([0, -1, 1, 2], dtype=torch.int32)
axis = 2
quant_min = -10
quant_max = 10
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
print(result.dtype)
