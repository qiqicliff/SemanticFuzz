import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert torch.isfinite(result).all()
assert result[0].item() == 1.0
torch.testing.assert_close(result[1], result[2])
assert torch.all(result > 0)
assert torch.all(result <= 1)
assert result[3] < result[1]
