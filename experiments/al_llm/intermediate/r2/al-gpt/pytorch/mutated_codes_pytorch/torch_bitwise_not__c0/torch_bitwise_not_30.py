import torch
input_tensor = torch.tensor([[0, 1, -1], [127, -128, 42]], dtype=torch.int8)
output_tensor = torch.empty_like(input_tensor)
result = torch.bitwise_not(input_tensor, out=output_tensor)
expected = torch.tensor([[-1, -2, 0], [-128, 127, -43]], dtype=torch.int8)
assert result is output_tensor
assert torch.equal(result, expected)
assert torch.equal(output_tensor, expected)
assert result.shape == input_tensor.shape
print("input:", input_tensor)
print("output:", output_tensor)
print("expected:", expected)
print("out_parameter_passed:", result is output_tensor)
print("value_check_passed:", torch.equal(result, expected))
print("dtype:", result.dtype)
print("shape:", result.shape)
