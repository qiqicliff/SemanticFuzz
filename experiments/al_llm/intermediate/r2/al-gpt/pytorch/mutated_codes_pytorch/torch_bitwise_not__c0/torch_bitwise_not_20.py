import torch
torch.manual_seed(0)
input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
assert torch.equal(result, expected)
assert result.dtype == input_tensor.dtype
assert result.shape == input_tensor.shape
assert torch.equal(torch.bitwise_not(result), input_tensor)
values = torch.randint(-1000, 1000, (5, 7), dtype=torch.int32)
actual = torch.bitwise_not(values)
reference = -values - 1
assert torch.equal(actual, reference)
assert torch.equal(torch.bitwise_not(actual), values)
assert torch.equal(input_tensor, torch.tensor([1, -2, 3, 0], dtype=torch.int32))
print("int32 tests passed")
