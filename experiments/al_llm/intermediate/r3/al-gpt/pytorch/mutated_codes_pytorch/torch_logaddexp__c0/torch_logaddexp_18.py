import torch

first = torch.tensor([-10000.0, -5000.0, -2500.0])
second = torch.tensor([-10001.0, -5001.0, -2499.0])
output = torch.empty_like(first)
returned = torch.logaddexp(first, second, out=output)
assert returned is output
assert torch.allclose(output, torch.logaddexp(first, second))
assert torch.isfinite(output).all()
assert output.shape == first.shape
assert output.dtype == first.dtype
assert torch.all(output >= torch.maximum(first, second))
assert torch.all(output <= torch.maximum(first, second) + 0.6932)
assert torch.allclose(torch.logaddexp(first, second), torch.logaddexp(second, first))
assert output[0] > first[0]
assert output[1] > first[1]
assert output[2] > second[2]
print(output)
