import torch
input_tensor = torch.tensor([-0.5, 1.25, 8.0], dtype=torch.float64)
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([0.5, -1.25, -8.0], dtype=torch.float64)
assert torch.allclose(output_tensor, expected)
assert output_tensor.dtype == torch.float64
assert torch.equal(torch.neg(output_tensor), input_tensor)
assert output_tensor.device == input_tensor.device
assert output_tensor.shape == input_tensor.shape
