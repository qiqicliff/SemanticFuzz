import torch

real = torch.randn(2, 3)
imag = torch.randn(2, 3)
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.dtype == real.dtype
assert torch.equal(output_tensor[..., 0], real)
assert torch.equal(output_tensor[..., 1], imag)
output_tensor[0, 0, 0] = 7.0
assert input_tensor[0, 0].real.item() == 7.0
print(output_tensor.shape)
