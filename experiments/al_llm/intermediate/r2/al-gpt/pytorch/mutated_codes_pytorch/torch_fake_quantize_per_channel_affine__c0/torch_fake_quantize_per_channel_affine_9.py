import torch
torch.manual_seed(1)
input = torch.linspace(-2, 2, steps=24, dtype=torch.float32).reshape(2, 3, 4)
scale = torch.tensor([0.25, 0.5, 1.0], dtype=torch.float32)
zero_point = torch.tensor([0, 4, -3], dtype=torch.int32)
axis = 1
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, -16, 15)
print(result)
print(result.shape)
print(result.dtype)
