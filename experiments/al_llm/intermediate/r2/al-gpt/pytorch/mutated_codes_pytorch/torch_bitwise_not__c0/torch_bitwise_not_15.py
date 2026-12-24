import torch
base = torch.tensor([[0, 1, 127], [128, 254, 255]], dtype=torch.uint8)
input_tensor = base.transpose(0, 1)
original = input_tensor.clone()
assert not input_tensor.is_contiguous()
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([[255, 127], [254, 1], [128, 0]], dtype=torch.uint8)
assert torch.equal(result, expected)
assert result.dtype == torch.uint8
assert result.shape == torch.Size([3, 2])
assert torch.equal(input_tensor, original)
assert torch.equal(torch.bitwise_not(result), original)
combined = torch.bitwise_or(input_tensor, result)
assert torch.equal(combined, torch.full_like(input_tensor, 255))
assert result.device == input_tensor.device
print(result)
