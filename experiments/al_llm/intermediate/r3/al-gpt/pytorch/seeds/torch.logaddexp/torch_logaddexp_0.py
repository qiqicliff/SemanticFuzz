import torch
import math

x = torch.tensor([-1000.0, -2.0, 0.0, 3.0])
y = torch.tensor([-1001.0, -3.0, 1.0, 2.0])
result = torch.logaddexp(x, y)
expected = torch.tensor([-1000.6865, -1.6867, 1.3133, 3.3133])
assert torch.allclose(result, expected, atol=1e-4)
assert result.shape == x.shape
assert torch.isfinite(result).all()
log_probability_a = torch.tensor([-1200.0, -900.0])
log_probability_b = torch.tensor([-1201.0, -901.0])
combined = torch.logaddexp(log_probability_a, log_probability_b)
assert torch.isfinite(combined).all()
assert torch.all(combined > log_probability_a)
assert torch.all(combined > log_probability_b)
direct = torch.log(torch.exp(log_probability_a - combined) + torch.exp(log_probability_b - combined)) + combined
assert torch.allclose(combined, direct)
assert torch.allclose(torch.logaddexp(x, y), torch.logaddexp(y, x))
assert torch.allclose(torch.logaddexp(x, x), x + math.log(2.0))
print(result)
