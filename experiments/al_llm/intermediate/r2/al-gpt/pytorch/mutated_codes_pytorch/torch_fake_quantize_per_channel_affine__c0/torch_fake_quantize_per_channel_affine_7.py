import torch
torch.manual_seed(3)
input = torch.tensor([[-100.0, -1.0, 0.0], [1.0, 100.0, 1000.0]], dtype=torch.float32)
scale = torch.tensor([0.01, 10.0], dtype=torch.float32)
zero_point = torch.tensor([128, 64], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 0, 0, 255)
assert result.shape == input.shape
assert torch.isfinite(result).all()
print(result)
print(result.min().item(), result.max().item())
