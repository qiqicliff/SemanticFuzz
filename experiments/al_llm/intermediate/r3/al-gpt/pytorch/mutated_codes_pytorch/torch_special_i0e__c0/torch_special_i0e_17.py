import torch
input_data = torch.tensor([-10.0, -3.0, 0.0, 3.0, 10.0])
result = torch.special.i0e(input_data)
assert result.numel() == 5
assert torch.allclose(result[0], result[4])
assert torch.allclose(result[1], result[3])
assert result[2].item() == 1.0
assert result.min() > 0
assert result.max() <= 1
assert result[0] < result[1] < result[2]
assert torch.isfinite(result).all()
assert result.dtype == torch.float32
