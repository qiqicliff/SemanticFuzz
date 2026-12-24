import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])

try:
    transposed = torch.transpose(input_data, 0, 1)
    reshaped = torch.reshape(transposed, (3, 2))
    result = torch.nanmean(reshaped, dim=1, keepdim=False)
except Exception:
    pass

assert result.shape == (3,)
assert result.dtype == torch.float32
assert not torch.isnan(result).all()
