import torch
input = torch.randn(9223372036854775807, 3, 4, 5, dtype=torch.float32)
scale = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
zero_point = torch.tensor([0, 1, 2], dtype=torch.int32)
result = torch.fake_quantize_per_channel_affine(input, scale, zero_point, 1,
    -128, 127)
assert result.dtype == torch.float32
assert result.shape == input.shape
assert not torch.isnan(result).any()
assert (result >= -128 * 0.1).all() and (result <= 127 * 0.3).all()
