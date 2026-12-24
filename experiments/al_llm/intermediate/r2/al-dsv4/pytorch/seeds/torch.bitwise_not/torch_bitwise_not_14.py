import torch
input_tensor = torch.tensor([True, False, True, False])
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([False, True, False, True])
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert result.shape == input_tensor.shape
assert result.is_contiguous()
print("input:", input_tensor)
print("result:", result)
print("expected:", expected)
print("dtype:", result.dtype)
print("shape:", result.shape)
for a, b in zip(input_tensor.tolist(), result.tolist()):
    assert a == (not b)
print("bitwise_not bool test passed")
