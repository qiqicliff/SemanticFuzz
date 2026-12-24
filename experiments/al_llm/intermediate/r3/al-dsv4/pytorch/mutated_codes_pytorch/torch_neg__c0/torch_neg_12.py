import torch

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
print("input:", input_tensor)
print("output:", output_tensor)


assert torch.equal(output_tensor, -input_tensor)
