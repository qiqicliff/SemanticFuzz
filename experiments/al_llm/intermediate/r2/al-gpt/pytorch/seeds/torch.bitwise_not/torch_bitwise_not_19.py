import torch
base = torch.tensor([[True, False, True], [False, True, False]], dtype=torch.bool)
x = base.t()
result = torch.bitwise_not(x)
expected = torch.tensor([[False, True], [True, False], [False, True]], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.shape == (3, 2)
assert result.dtype == torch.bool
assert torch.equal(torch.bitwise_not(result), x)
assert torch.equal(result, torch.logical_not(x))
assert result.device == x.device
assert result.is_contiguous()
assert result.numel() == 6
assert bool(result[0, 0])
assert not bool(result[1, 0])
assert bool(result[1, 1])
assert not bool(result[2, 0])
assert bool(result[2, 1])
print("transposed boolean tensor passed")
