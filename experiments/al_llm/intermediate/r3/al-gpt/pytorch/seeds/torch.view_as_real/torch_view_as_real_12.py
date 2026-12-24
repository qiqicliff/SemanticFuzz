import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (3, 4, 2)
assert torch.allclose(output_tensor[..., 0], input_tensor.real)
assert torch.allclose(output_tensor[..., 1], input_tensor.imag)
output_tensor[0, 0, 0] = 7.0
assert input_tensor[0, 0].real == 7.0
print(output_tensor.shape)
print(output_tensor.dtype)
print(output_tensor[0, 0])
