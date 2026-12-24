import torch

x = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
original = x.clone()
result = torch.bitwise_not(x)
expected = torch.tensor([[False, True], [True, False]], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert torch.equal(x, original)
out = torch.empty_like(x)
returned = torch.bitwise_not(x, out=out)
assert returned is out
assert torch.equal(out, expected)
assert torch.equal(torch.bitwise_not(result), x)
assert result.shape == (2, 2)
print("boolean tests passed")
