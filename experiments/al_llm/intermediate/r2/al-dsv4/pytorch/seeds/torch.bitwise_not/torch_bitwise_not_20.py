import torch
input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("expected:", expected)
print("result:", result)
print("dtype:", result.dtype)
assert result.dtype == expected.dtype
assert result.shape == expected.shape
assert torch.equal(result, expected)
assert torch.equal(torch.bitwise_not(input_tensor, out=result), expected)
print("bitwise_not int32 test passed")
result_again = torch.bitwise_not(input_tensor)
assert result_again is not result
print("done")
