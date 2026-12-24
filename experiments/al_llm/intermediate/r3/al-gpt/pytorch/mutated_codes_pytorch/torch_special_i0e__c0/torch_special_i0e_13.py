import torch
input_data = torch.tensor([[-3.0, -1.0, 0.0], [3.0, 1.0, 0.0]], dtype=torch.float64)
result = torch.special.i0e(input_data)
assert result.shape == (2, 3)
assert result.dtype == torch.float64
assert torch.isfinite(result).all()
torch.testing.assert_close(result[0, 0], result[1, 0])
torch.testing.assert_close(result[0, 1], result[1, 1])
assert result[0, 2].item() == 1.0
assert torch.all(result > 0)
assert result[0, 0] < result[0, 1] < result[0, 2]
