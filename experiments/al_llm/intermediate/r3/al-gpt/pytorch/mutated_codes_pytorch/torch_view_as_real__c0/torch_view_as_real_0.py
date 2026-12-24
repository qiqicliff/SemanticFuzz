import torch

real = torch.randn(2, 3, dtype=torch.float64)
imag = torch.randn(2, 3, dtype=torch.float64)
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert torch.equal(output_tensor[..., 0], real)
assert torch.equal(output_tensor[..., 1], imag)
assert output_tensor.dtype == torch.float64
assert output_tensor.data_ptr() == input_tensor.data_ptr()
output_tensor[0, 0, 0] = 5
assert input_tensor[0, 0].real == 5
print(output_tensor.shape)
