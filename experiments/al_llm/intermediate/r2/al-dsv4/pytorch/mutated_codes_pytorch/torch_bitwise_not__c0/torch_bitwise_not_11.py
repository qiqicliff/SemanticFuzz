import torch

input_tensor = torch.tensor([0, 1, 2, 255], dtype=torch.uint8)
result = torch.bitwise_not(input_tensor)
print("Input:", input_tensor)
print("Result:", result)
expected = torch.tensor([255, 254, 253, 0], dtype=torch.uint8)
assert torch.equal(result, expected)
out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert result.dtype == torch.uint8
assert result.shape == input_tensor.shape
print("dtype:", result.dtype)
print("shape:", result.shape)
print("All assertions passed")
