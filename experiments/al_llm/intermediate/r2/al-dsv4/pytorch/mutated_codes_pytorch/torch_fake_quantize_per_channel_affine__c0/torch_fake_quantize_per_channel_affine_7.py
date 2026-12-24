import torch
input = torch.randn(3, dtype=torch.float32)
scale = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float32)
zero_point = torch.tensor([-1, 0, 1], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 0, -128, 127)
print(result)
print(result.shape)
print(result.dtype)
