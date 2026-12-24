import torch

x = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(x)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
assert torch.equal(result, expected)
assert result.dtype == x.dtype
assert result.shape == x.shape
y = torch.bitwise_not(result)
assert torch.equal(y, x)
assert torch.equal(x, torch.tensor([1, -2, 3, 0], dtype=torch.int32))
scalar = torch.tensor(7, dtype=torch.int32)
scalar_result = torch.bitwise_not(scalar)
assert scalar_result.item() == -8
assert scalar_result.ndim == 0
print("integer and scalar tests passed")
