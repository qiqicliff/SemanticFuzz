import torch
input_tensor = torch.tensor([True, False, False, True], dtype=torch.bool)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([False, True, True, False], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
print("input:", input_tensor)
print("result:", result)
print("expected:", expected)
print("logical_not_passed:", torch.equal(result, expected))
second = torch.bitwise_not(result)
assert torch.equal(second, input_tensor)
print("double_not:", second)
print("double_not_passed:", torch.equal(second, input_tensor))
