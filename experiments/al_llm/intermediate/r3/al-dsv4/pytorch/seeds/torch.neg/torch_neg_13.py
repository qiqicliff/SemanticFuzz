import torch

input_tensor = torch.tensor([[1, -2], [3, -4]])
output_tensor = torch.empty_like(input_tensor)
torch.neg(input_tensor, out=output_tensor)

print(output_tensor)

assert torch.equal(output_tensor, -input_tensor)
