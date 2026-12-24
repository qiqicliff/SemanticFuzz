import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
out_tensor = torch.empty(2, dtype=torch.float32)

try:
    result1 = torch.nanmean(input_data, dim=1, keepdim=False)
    torch.nanmean(input_data, dim=1, keepdim=False, out=out_tensor)
except Exception:
    pass

assert result1.shape == out_tensor.shape
assert result1.dtype == out_tensor.dtype
assert torch.allclose(result1, out_tensor, atol=1e-4)
