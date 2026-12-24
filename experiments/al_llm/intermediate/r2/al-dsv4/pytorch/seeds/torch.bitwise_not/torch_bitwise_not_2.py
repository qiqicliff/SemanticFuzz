import torch

input_tensor = torch.tensor([[1, -2], [3, -4]], dtype=torch.int64)
expected = torch.tensor([[-2, 1], [-4, 3]], dtype=torch.int64)
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("result:", result)
assert result.dtype == torch.int64
assert result.shape == (2, 2)
assert torch.equal(result, expected)
out_tensor = torch.empty(2, 2, dtype=torch.int64)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert out_tensor.shape == input_tensor.shape
assert torch.equal(torch.bitwise_not(result), input_tensor)
print("program3 ok")
