import torch
input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
assert torch.equal(result, expected)
assert result.dtype == torch.int32
print("input:", input_tensor)
print("result:", result)
print("expected:", expected)
print("test_passed:", torch.equal(result, expected))
second = torch.bitwise_not(result)
assert torch.equal(second, input_tensor)
print("double_not:", second)
print("double_not_passed:", torch.equal(second, input_tensor))
