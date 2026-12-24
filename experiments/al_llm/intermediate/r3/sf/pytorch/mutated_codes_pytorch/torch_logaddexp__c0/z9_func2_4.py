import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])

result1 = torch.logaddexp(x, y)

x_copy = x.clone()
try:
    torch.logaddexp(x_copy, y, out=x_copy)
except Exception:
    pass

assert result1.shape == x.shape
assert result1.dtype == x.dtype
assert not torch.isnan(result1).any()
assert not torch.isinf(result1).any()

assert torch.allclose(result1, x_copy, atol=1e-4)

out_tensor = torch.empty_like(x)
try:
    torch.logaddexp(x, y, out=out_tensor)
except Exception:
    pass
assert torch.allclose(result1, out_tensor, atol=1e-4)

x_inf = torch.tensor([float('inf'), 1.0, -float('inf')])
y_inf = torch.tensor([1.0, float('inf'), float('inf')])
result_inf = torch.logaddexp(x_inf, y_inf)
assert torch.isinf(result_inf).sum() == 1
assert result_inf[0] == float('inf')
assert result_inf[1] == float('inf')
assert not torch.isnan(result_inf[2])
