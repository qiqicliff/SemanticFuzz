import torch
input_tensor = torch.tensor([[True, False], [False, True]], dtype=torch.bool)
original = input_tensor.clone()
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([[False, True], [True, False]], dtype=torch.bool)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert result.shape == torch.Size([2, 2])
assert torch.equal(input_tensor, original)
assert torch.equal(result, torch.logical_not(input_tensor))
restored = torch.bitwise_not(result)
assert torch.equal(restored, original)
assert not torch.any(torch.logical_and(input_tensor, result)).item()
assert torch.all(torch.logical_or(input_tensor, result)).item()
assert result.device == input_tensor.device
print(result)
