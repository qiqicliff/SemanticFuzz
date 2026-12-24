import torch

input_tensor = torch.tensor([True, False, True], dtype=torch.bool)
expected = torch.tensor([False, True, False], dtype=torch.bool)
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("result:", result)
assert result.dtype == torch.bool
assert result.shape == (3,)
assert torch.equal(result, expected)
out_tensor = torch.empty(3, dtype=torch.bool)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert out_tensor.dtype == torch.bool
assert torch.equal(torch.bitwise_not(result), input_tensor)
print("program4 ok")
