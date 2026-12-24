import torch

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("result:", result)
assert result.dtype == input_tensor.dtype
assert result.shape == input_tensor.shape
assert torch.equal(result, expected)
out_tensor = torch.empty_like(input_tensor)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert out_tensor.dtype == input_tensor.dtype
assert torch.equal(torch.bitwise_not(input_tensor, out=result), expected)
print("program1 ok")
