import torch
input = torch.randn(2, 5, 3, dtype=torch.float32)
scale = torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0], dtype=torch.float32)
zero_point = torch.tensor([0, 0, 0, 0, 0], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 1, -100, 100)
print(result)
print(result.shape)
print(result.dtype)
