import torch
import tempfile
import os

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False)

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save(result, tmp.name)
        loaded = torch.load(tmp.name)
        result_loaded = torch.nanmean(loaded, dim=0, keepdim=False)
    except Exception:
        pass

assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
