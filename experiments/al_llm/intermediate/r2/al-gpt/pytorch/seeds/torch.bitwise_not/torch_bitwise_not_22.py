import torch
input_tensor = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
original = input_tensor.clone()
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([[False, True], [True, False]], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert torch.equal(input_tensor, original)
out = torch.empty_like(input_tensor)
returned = torch.bitwise_not(input_tensor, out=out)
assert returned is out
assert torch.equal(out, torch.logical_not(input_tensor))
scalar = torch.tensor(True)
assert torch.bitwise_not(scalar).item() is False
assert torch.equal(torch.bitwise_not(result), input_tensor)
print("bool tests passed")
