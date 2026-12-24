import torch

input_tensor = torch.tensor([[1, -2], [3, -4]])
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([[-1, 2], [-3, 4]])
assert torch.equal(output_tensor, expected)

print(output_tensor)
