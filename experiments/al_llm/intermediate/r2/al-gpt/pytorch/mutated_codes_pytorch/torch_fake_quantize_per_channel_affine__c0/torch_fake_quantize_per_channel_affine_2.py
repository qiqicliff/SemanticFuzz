import torch
torch.manual_seed(2)
input = torch.randn(2, 3, 4, dtype=torch.float32)
scale = torch.tensor([0.125, 0.25, 0.5, 1.0], dtype=torch.float32)
zero_point = torch.tensor([-2, 0, 2, 4], dtype=torch.int32)
axis = 2
quant_min = -16
quant_max = 15
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
