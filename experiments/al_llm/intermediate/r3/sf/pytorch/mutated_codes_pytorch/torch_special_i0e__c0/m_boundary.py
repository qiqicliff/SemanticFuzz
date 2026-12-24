import torch

input_data = torch.tensor([float('inf'), float('-inf'), float('nan'), 0.0, 1.0, -1.0, 2.5, 10.0, -5.0, -2**31, 2**63-1])
result = torch.special.i0e(input_data)
assert result.shape == input_data.shape
assert result.dtype == input_data.dtype
assert not torch.isnan(result).any()
assert (result >= 0).all()
