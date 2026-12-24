import torch
import tempfile
import os

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])

with tempfile.NamedTemporaryFile() as tmp:
    try:
        torch.save({'x': x, 'y': y}, tmp.name)
        data = torch.load(tmp.name)
        x_loaded = data['x']
        y_loaded = data['y']
        result = torch.logaddexp(x_loaded, y_loaded)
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
