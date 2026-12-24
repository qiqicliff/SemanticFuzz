import torch

input_tensor = torch.tensor([True, False, True], dtype=torch.bool)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([False, True, False], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert result.shape == input_tensor.shape
assert result.tolist() == [False, True, False]
assert torch.equal(torch.bitwise_not(result), input_tensor)
assert result.device == input_tensor.device
assert result.numel() == 3
assert result.is_contiguous()
assert torch.equal(torch.bitwise_not(input_tensor), expected)
assert input_tensor.tolist() == [True, False, True]
