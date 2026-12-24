import torch
torch.manual_seed(3)
input = torch.tensor([[-3.0, -1.0, 0.0, 1.0], [2.0, 4.0, 6.0, 8.0]], dtype=torch.float32)
scale = torch.tensor([0.5, 2.0], dtype=torch.float32)
zero_point = torch.tensor([-2, 3], dtype=torch.int32)
axis = 0
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, axis, -8, 7)
print(result)
print(result.shape)
print(result.dtype)
