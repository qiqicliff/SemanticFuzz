import torch

input_tensor = torch.tensor([[1, -2], [3, -4]])

output_tensor = torch.neg(input_tensor)

assert output_tensor.tolist() == [[-1, 2], [-3, 4]]

print(output_tensor)
