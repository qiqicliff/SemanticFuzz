import torch
input_tensor = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807, 9223372036854775807])
output_tensor = torch.neg(input_tensor)
assert output_tensor.shape == input_tensor.shape
assert output_tensor.dtype == input_tensor.dtype
assert torch.all(output_tensor == torch.tensor([-1.0, 2.0, -3.5, 4.2]))
