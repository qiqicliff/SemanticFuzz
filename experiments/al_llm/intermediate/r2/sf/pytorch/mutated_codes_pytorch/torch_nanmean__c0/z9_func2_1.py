import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]], requires_grad=True)

try:
    result = torch.nanmean(input_data, dim=1, keepdim=False)
    grad_output = torch.autograd.grad(result.sum(), input_data, create_graph=True)[0]
except Exception:
    pass

assert result.shape == (2,)
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
