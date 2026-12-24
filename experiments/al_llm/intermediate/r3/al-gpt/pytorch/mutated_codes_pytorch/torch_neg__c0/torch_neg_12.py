import torch

input_tensor = torch.tensor([0.0, 2.5, -3.0])
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([0.0, -2.5, 3.0])
assert torch.equal(output_tensor, expected)

print(output_tensor)
