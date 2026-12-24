import torch
input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
print(output_tensor)
print(output_tensor.shape)
print(output_tensor.dtype)
print(torch.equal(output_tensor, -input_tensor))
