import torch

input_tensor = torch.arange(-5, 5)
output_tensor = torch.neg(input_tensor)

print(input_tensor)
print(output_tensor)

assert output_tensor.dtype == input_tensor.dtype
