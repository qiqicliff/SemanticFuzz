import torch
torch.manual_seed(1)
input = torch.randn(4, 2, 3, dtype=torch.float32)
scale = torch.tensor([0.05, 0.1, 0.2, 0.4], dtype=torch.float32)
zero_point = torch.tensor([0, 3, 7, 10], dtype=torch.int32)
axis = 0
quant_min = 0
quant_max = 255
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
