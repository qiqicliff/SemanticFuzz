import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], dtype=torch.float32)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        result = torch.nanmean(input_data, dim=1, keepdim=False)
except Exception:
    pass

assert result.shape == (2,)
assert result.dtype == torch.bfloat16
assert not torch.isnan(result).all()
