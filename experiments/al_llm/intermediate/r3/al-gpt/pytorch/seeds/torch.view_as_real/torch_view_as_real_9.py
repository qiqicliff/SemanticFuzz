import torch

real_part = torch.arange(6, dtype=torch.float64).reshape(2, 3)
imag_part = torch.full((2, 3), -2.5, dtype=torch.float64)
input_tensor = torch.complex(real_part, imag_part)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.dtype == torch.float64
assert torch.equal(output_tensor[..., 0], real_part)
assert torch.equal(output_tensor[..., 1], imag_part)
assert output_tensor.is_contiguous()
print(output_tensor)
print("last dimension stores real and imaginary values")
