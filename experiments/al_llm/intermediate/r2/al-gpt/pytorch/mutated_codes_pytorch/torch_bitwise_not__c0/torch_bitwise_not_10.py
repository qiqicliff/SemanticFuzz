import torch

input_tensor = torch.tensor([[0, 1], [-1, 2]], dtype=torch.int64)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([[-1, -2], [0, -3]], dtype=torch.int64)
assert torch.equal(result, expected)
assert result.dtype == torch.int64
assert result.shape == (2, 2)
assert result.tolist() == [[-1, -2], [0, -3]]
assert torch.equal(torch.bitwise_not(result), input_tensor)
assert result.device == input_tensor.device
assert result.numel() == 4
assert result.is_contiguous()
assert torch.equal(torch.bitwise_not(input_tensor), expected)
assert input_tensor.tolist() == [[0, 1], [-1, 2]]
