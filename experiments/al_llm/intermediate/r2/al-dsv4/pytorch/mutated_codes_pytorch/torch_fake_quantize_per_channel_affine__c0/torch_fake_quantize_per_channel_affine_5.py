import torch
input = torch.randn(3, 4, 5, dtype=torch.float32)
scale = torch.tensor([0.05, 0.1, 0.15, 0.2], dtype=torch.float32)
zero_point = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 2, 0, 255)
print(result)
print(result.shape)
print(result.dtype)
