import torch
import torch.fx

def forward_with_nanmean(x):
    return torch.nanmean(x, dim=1, keepdim=False)

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])

try:
    traced = torch.fx.symbolic_trace(forward_with_nanmean)
    result = traced(input_data)
except Exception:
    pass

assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
