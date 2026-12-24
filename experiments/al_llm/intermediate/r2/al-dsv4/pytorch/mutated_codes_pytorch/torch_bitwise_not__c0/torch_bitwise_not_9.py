import torch

input_tensor = torch.tensor([True, False, True, False])
result = torch.bitwise_not(input_tensor)
print("Input:", input_tensor)
print("Result:", result)
expected = torch.tensor([False, True, False, True])
assert torch.equal(result, expected)
out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert result.dtype == torch.bool
assert result.shape == input_tensor.shape
print("dtype:", result.dtype)
print("shape:", result.shape)
print("All assertions passed")
