import torch
input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
assert torch.equal(result, expected)
out = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out)
assert torch.equal(out, expected)
print("input:", input_tensor)
print("result:", result)
print("dtype:", result.dtype)
print("shape:", result.shape)
assert result.dtype == torch.int32
assert result.shape == input_tensor.shape
assert result.device == input_tensor.device
print("bitwise_not int32 test passed")
