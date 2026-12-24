import torch

input_tensor = torch.tensor([[1, -2, 3], [0, -5, 7]], dtype=torch.int64)
result = torch.bitwise_not(input_tensor)
print("Input:", input_tensor)
print("Result:", result)
expected = torch.tensor([[-2, 1, -4], [-1, 4, -8]], dtype=torch.int64)
assert torch.equal(result, expected)
out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert result.dtype == torch.int64
assert result.shape == (2, 3)
print("dtype:", result.dtype)
print("shape:", result.shape)
print("All assertions passed")
