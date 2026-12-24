import torch

input_tensor = torch.tensor([0, 1, 255, 128], dtype=torch.uint8)
expected = torch.tensor([255, 254, 0, 127], dtype=torch.uint8)
result = torch.bitwise_not(input_tensor)
print("input:", input_tensor)
print("result:", result)
assert result.dtype == torch.uint8
assert result.shape == (4,)
assert torch.equal(result, expected)
out_tensor = torch.zeros(4, dtype=torch.uint8)
torch.bitwise_not(input_tensor, out=out_tensor)
assert torch.equal(out_tensor, expected)
assert out_tensor.dtype == torch.uint8
assert torch.equal(torch.bitwise_not(input_tensor), expected)
print("program2 ok")
