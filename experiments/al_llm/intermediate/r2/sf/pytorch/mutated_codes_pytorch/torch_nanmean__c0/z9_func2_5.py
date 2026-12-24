import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float32)

try:
    softmax_out = torch.softmax(input_data, dim=1)
    result = torch.nanmean(softmax_out, dim=1, keepdim=False)
except Exception:
    pass

assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
