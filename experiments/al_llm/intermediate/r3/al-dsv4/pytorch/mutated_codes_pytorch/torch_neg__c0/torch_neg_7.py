import torch

input_tensor = torch.tensor([0.0, -1.0, 2.0])

output_tensor = torch.empty_like(input_tensor)
torch.neg(input_tensor, out=output_tensor)

assert torch.equal(output_tensor, torch.tensor([0.0, 1.0, -2.0]))
print(output_tensor)
