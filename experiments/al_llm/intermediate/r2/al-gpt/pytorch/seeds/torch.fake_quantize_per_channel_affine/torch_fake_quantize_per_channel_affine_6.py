import torch
torch.manual_seed(2)
input = torch.randn(2, 2, 3, dtype=torch.float32)
scale = torch.tensor([0.2, 0.4, 0.8], dtype=torch.float32)
zero_point = torch.tensor([0, 5, 10], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 2, 0, 15)
assert result.shape == input.shape
assert torch.all(result >= 0)
assert torch.all(result <= 12)
print(input)
print(result)
