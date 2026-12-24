import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], requires_grad=True)
optimizer = torch.optim.Adam([input_data], lr=0.01)

try:
    result = torch.nanmean(input_data, dim=1, keepdim=False)
    loss = result.sum()
    loss.backward()
    optimizer.step()
except Exception:
    pass

assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
