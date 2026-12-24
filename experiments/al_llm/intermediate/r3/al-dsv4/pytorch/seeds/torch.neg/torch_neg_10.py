import torch
input_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
output_tensor = torch.neg(input_tensor)
expected = -input_tensor
assert torch.equal(output_tensor, expected)
print("input:", input_tensor)
print("output:", output_tensor)
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
