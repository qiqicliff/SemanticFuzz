import torch
input_tensor = torch.tensor([0.0, 2.5, -3.0])
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([0.0, -2.5, 3.0])
assert torch.equal(output_tensor, expected)
assert output_tensor.shape == input_tensor.shape
assert torch.equal(torch.neg(output_tensor), input_tensor)
assert output_tensor.dtype == input_tensor.dtype
assert output_tensor.device == input_tensor.device
