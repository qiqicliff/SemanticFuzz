import torch
x = torch.tensor([0, 1, -1, -2], dtype=torch.int32)
result = torch.bitwise_not(x)
expected = torch.tensor([-1, -2, 0, 1], dtype=torch.int32)
assert torch.equal(result, expected)
assert result.dtype == torch.int32
assert result.shape == x.shape
assert torch.equal(torch.bitwise_not(result), x)
assert torch.equal(result, ~x)
assert result.device == x.device
assert result.is_contiguous()
assert result.numel() == 4
assert result[0].item() == -1
assert result[1].item() == -2
assert result[2].item() == 0
assert result[3].item() == 1
print("integer vector passed")
