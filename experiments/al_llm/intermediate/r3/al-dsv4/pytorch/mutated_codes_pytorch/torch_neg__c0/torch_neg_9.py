import torch
input_tensor = torch.tensor([[1, -2], [3, -4]])
output_tensor = torch.empty_like(input_tensor)
torch.neg(input_tensor, out=output_tensor)
expected = torch.tensor([[-1, 2], [-3, 4]])
assert torch.equal(output_tensor, expected)
print("neg with out:", output_tensor)
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
