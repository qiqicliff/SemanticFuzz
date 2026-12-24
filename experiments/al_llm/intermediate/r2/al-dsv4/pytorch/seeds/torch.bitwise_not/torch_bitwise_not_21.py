import torch
input_tensor = torch.tensor([True, False, True, False])
expected = torch.tensor([False, True, False, True])
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("expected:", expected)
print("result:", result)
print("dtype:", result.dtype)
assert result.dtype == torch.bool
assert torch.equal(result, expected)
scalar_input = torch.tensor(True)
scalar_result = torch.bitwise_not(scalar_input)
print("scalar input:", scalar_input)
print("scalar result:", scalar_result)
assert scalar_result.item() == False
print("bitwise_not bool test passed")
