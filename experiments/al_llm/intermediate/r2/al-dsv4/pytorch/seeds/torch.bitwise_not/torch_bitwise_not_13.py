import torch
input_tensor = torch.tensor([0, 1, 255, 128], dtype=torch.uint8)
result = torch.bitwise_not(input_tensor)
expected = torch.tensor([255, 254, 0, 127], dtype=torch.uint8)
assert torch.equal(result, expected)
assert result.dtype == torch.uint8
assert result.shape == (4,)
assert result.is_contiguous()
print("input:", input_tensor)
print("result:", result)
print("expected:", expected)
print("dtype:", result.dtype)
print("shape:", result.shape)
for i in range(input_tensor.numel()):
    assert result[i].item() == (~input_tensor[i].item()) & 0xFF
print("bitwise_not uint8 test passed")
