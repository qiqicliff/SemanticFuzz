import torch
import math

x = torch.tensor([1000.0, -1000.0, 0.0], dtype=torch.float64)
y = torch.tensor([1000.0, -1000.0, 0.0], dtype=torch.float64)
result = torch.logaddexp(x, y)
print(result)
print(result[0].item())
print(result[1].item())
print(result[2].item())
expected0 = 1000.0 + math.log(2.0)
expected1 = -1000.0 + math.log(2.0)
expected2 = math.log(2.0)
print("expected:", expected0, expected1, expected2)
assert abs(result[0].item() - expected0) < 1e-9
assert abs(result[1].item() - expected1) < 1e-9
assert abs(result[2].item() - expected2) < 1e-9
naive = torch.log(torch.exp(x) + torch.exp(y))
print(naive)
assert torch.isfinite(result).all()
assert not torch.isfinite(naive).all()
print("stable")
print("done")
