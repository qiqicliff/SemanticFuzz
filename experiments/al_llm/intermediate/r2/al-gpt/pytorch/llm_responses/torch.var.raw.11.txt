import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=1, keepdim=True)
expected = torch.tensor([[4.5, 4.5, 4.5]])
assert result.shape == (1, 3)
assert torch.allclose(result, expected)
assert result.size(0) == 1
assert result.size(1) == input_data.size(1)
assert torch.isfinite(result).all()
print(result)

import torch

input_data = torch.tensor([[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]])
result = torch.var(input_data, dim=1, correction=0, keepdim=True)
expected = torch.tensor([[1.0], [1.0], [1.0]])
assert result.shape == (3, 1)
assert torch.allclose(result, expected)
assert result.size(1) == 1
assert result.size(0) == input_data.size(0)
assert torch.isfinite(result).all()
print(result)
