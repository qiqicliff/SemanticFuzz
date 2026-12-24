import torch

real_part = torch.randn(2, 3, 4)
imag_part = torch.randn(2, 3, 4)
input_tensor = torch.complex(real_part, imag_part)
transposed = input_tensor.transpose(0, 1)
output_tensor = torch.view_as_real(transposed)
assert output_tensor.shape == (3, 2, 4, 2)
assert torch.equal(output_tensor[..., 0], transposed.real)
assert torch.equal(output_tensor[..., 1], transposed.imag)
assert torch.view_as_complex(output_tensor).equal(transposed)
assert output_tensor.stride()[-1] == 1
print(output_tensor.shape)
