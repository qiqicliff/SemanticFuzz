import torch

input_tensor = torch.tensor(-7.5)

output_tensor = torch.neg(input_tensor)

assert output_tensor.item() == 7.5

print(output_tensor)
