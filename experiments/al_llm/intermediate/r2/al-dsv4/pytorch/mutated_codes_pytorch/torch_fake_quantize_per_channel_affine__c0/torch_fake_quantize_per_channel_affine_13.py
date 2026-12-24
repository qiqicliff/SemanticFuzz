import torch
input = torch.randn(2, 3, 4, 5, dtype=torch.float32)
scale = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
zero_point = torch.tensor([-10, 0, 10], dtype=torch.int32)
axis = 1
quant_min = 0
quant_max = 255
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, quant_min, quant_max)
print(result)
print(result.dtype)
