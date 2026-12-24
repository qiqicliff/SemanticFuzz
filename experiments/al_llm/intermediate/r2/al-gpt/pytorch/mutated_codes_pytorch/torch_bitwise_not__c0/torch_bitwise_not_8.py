import torch

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([-2, 1, -4, -1], dtype=torch.int32)
assert torch.equal(result, expected)
assert result.dtype == torch.int32
assert result.shape == input_tensor.shape
assert torch.equal(torch.bitwise_not(result), input_tensor)
assert result.device == input_tensor.device
assert result.numel() == 4
assert result.is_contiguous()
assert result.tolist() == [-2, 1, -4, -1]
assert torch.equal(torch.bitwise_not(input_tensor), expected)
assert not torch.equal(result, input_tensor)
assert input_tensor.tolist() == [1, -2, 3, 0]
