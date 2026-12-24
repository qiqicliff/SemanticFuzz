import torch
x = torch.tensor([True, False, True, False], dtype=torch.bool)
result = torch.bitwise_not(x)
expected = torch.tensor([False, True, False, True], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert result.shape == x.shape
assert torch.equal(torch.bitwise_not(result), x)
assert torch.equal(result, torch.logical_not(x))
assert result.device == x.device
assert result.is_contiguous()
assert result.numel() == 4
assert bool(result[1])
assert not bool(result[0])
assert bool(result[3])
assert not bool(result[2])
print("boolean vector passed")
