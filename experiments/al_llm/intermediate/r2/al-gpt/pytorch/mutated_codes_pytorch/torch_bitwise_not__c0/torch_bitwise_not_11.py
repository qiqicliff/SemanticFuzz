import torch

input_tensor = torch.tensor([7, 12, 0, -8], dtype=torch.uint8)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([248, 243, 255, 247], dtype=torch.uint8)
assert torch.equal(result, expected)
assert result.dtype == torch.uint8
assert result.shape == input_tensor.shape
assert result.tolist() == [248, 243, 255, 247]
assert torch.equal(torch.bitwise_not(result), input_tensor)
assert result.device == input_tensor.device
assert result.numel() == 4
assert result.is_contiguous()
assert torch.equal(torch.bitwise_not(input_tensor), expected)
assert input_tensor.tolist() == [7, 12, 0, 248]
