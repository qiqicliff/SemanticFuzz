import torch
torch.manual_seed(1)
input = torch.tensor([[-1.5, -0.25, 0.75], [1.2, 2.6, -3.1]], dtype=torch.float32)
scale = torch.tensor([0.5, 1.0], dtype=torch.float32)
zero_point = torch.tensor([2, -1], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 0, -4, 3)
assert result.shape == input.shape
assert torch.isfinite(result).all()
print(result)
print(result.flatten().tolist())
