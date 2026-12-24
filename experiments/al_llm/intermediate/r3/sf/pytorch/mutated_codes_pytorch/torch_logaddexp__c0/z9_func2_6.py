import torch

x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
y = torch.tensor([[2.0, 3.0], [4.0, 5.0]])

try:
    x_softmax = torch.softmax(x, dim=-1)
    y_softmax = torch.softmax(y, dim=-1)
    result = torch.logaddexp(x_softmax, y_softmax)
    result_clamped = torch.clamp(result, min=0.0, max=1.0)
except Exception:
    pass

assert result.shape == x.shape
assert result.dtype == x.dtype
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()

out_tensor = torch.empty_like(x)
try:
    torch.logaddexp(x, y, out=out_tensor)
except Exception:
    pass
assert torch.allclose(result, out_tensor, atol=1e-4)

x_inf = torch.tensor([float('inf'), 1.0, -float('inf')])
y_inf = torch.tensor([1.0, float('inf'), float('inf')])
result_inf = torch.logaddexp(x_inf, y_inf)
assert torch.isinf(result_inf).sum() == 1
assert result_inf[0] == float('inf')
assert result_inf[1] == float('inf')
assert not torch.isnan(result_inf[2])
