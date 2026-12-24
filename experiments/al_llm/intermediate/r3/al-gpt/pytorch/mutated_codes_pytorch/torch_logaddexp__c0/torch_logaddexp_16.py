import torch
import math

x = torch.tensor([-1000.0, -2000.0, -3000.0])
y = torch.tensor([-1001.0, -1999.0, -3001.0])
result = torch.logaddexp(x, y)
expected = torch.tensor([-1000.6865, -1998.6865, -3000.6865])
assert torch.allclose(result, expected, atol=1e-3)
assert torch.isfinite(result).all()
assert result[0] > x[0]
assert result[1] > y[1]
assert result[2] > x[2]
for a, b, c in zip(x, y, result):
    assert c >= max(a, b)
    assert c <= max(a, b) + math.log(2)
assert result.shape == x.shape
assert result.dtype == x.dtype
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
print(result)
