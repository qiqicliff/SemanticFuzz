import torch
values = [1, -2, 3, 0]
input_tensor = torch.tensor(values, dtype=torch.int32)
original = input_tensor.clone()
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
assert torch.equal(result, expected)
assert torch.equal(input_tensor, original)
assert result.dtype == torch.int32
assert result.shape == input_tensor.shape
restored = torch.bitwise_not(result)
assert torch.equal(restored, input_tensor)
assert torch.equal(result, -input_tensor - 1)
assert result.device == input_tensor.device
assert result.data_ptr() != input_tensor.data_ptr()
print(result)
