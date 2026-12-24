import torch

real_part = torch.randn(2, 3)
imag_part = torch.randn(2, 3)
input_tensor = torch.complex(real_part, imag_part)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert torch.equal(output_tensor[..., 0], real_part)
assert torch.equal(output_tensor[..., 1], imag_part)
output_tensor[..., 0] = 5
assert torch.all(input_tensor.real == 5)
assert torch.equal(output_tensor[..., 1], imag_part)
print(output_tensor.shape)
