import torch
torch.manual_seed(3)
input = torch.randn(1, 2, 3, 4, dtype=torch.float32)
scale = torch.tensor([0.01, 0.05, 0.1, 0.2], dtype=torch.float32)
zero_point = torch.tensor([128, 120, 100, 80], dtype=torch.int32)
axis = -1
quant_min = 0
quant_max = 255
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
