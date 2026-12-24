import torch
input_tensor = torch.tensor([0, -1, 2**40, -(2**40)], dtype=torch.int64)
original = input_tensor.clone()
out_tensor = torch.empty_like(input_tensor)
result = torch.bitwise_not(input_tensor, out=out_tensor)
expected = torch.tensor([-1, 0, -(2**40) - 1, 2**40 - 1], dtype=torch.int64)
assert result is out_tensor
assert result.data_ptr() == out_tensor.data_ptr()
assert torch.equal(out_tensor, expected)
assert torch.equal(input_tensor, original)
assert result.dtype == input_tensor.dtype
assert result.shape == input_tensor.shape
restored = torch.bitwise_not(out_tensor)
assert torch.equal(restored, original)
assert torch.equal(result, -input_tensor - 1)
print(out_tensor)
