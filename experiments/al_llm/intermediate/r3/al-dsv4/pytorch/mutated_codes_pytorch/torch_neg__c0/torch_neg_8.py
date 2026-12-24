import torch
input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([-1.0, 2.0, -3.5, 4.2])
assert torch.equal(output_tensor, expected)
print("neg result:", output_tensor)
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
