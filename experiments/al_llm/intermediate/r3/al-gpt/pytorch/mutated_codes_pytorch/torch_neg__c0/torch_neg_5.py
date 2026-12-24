import torch
input_tensor = torch.tensor([[1.0, -2.0], [3.5, -4.2]])
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([[-1.0, 2.0], [-3.5, 4.2]])
assert torch.allclose(output_tensor, expected)
assert output_tensor.ndim == 2
assert output_tensor.shape == input_tensor.shape
assert torch.allclose(torch.neg(output_tensor), input_tensor)
assert output_tensor.dtype == input_tensor.dtype
