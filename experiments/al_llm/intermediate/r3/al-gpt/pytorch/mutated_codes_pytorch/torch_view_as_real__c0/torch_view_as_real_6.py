import torch

real_part = torch.randn(2, 3, 4, dtype=torch.float32)
imag_part = torch.randn(2, 3, 4, dtype=torch.float32)
input_tensor = torch.complex(real_part, imag_part)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 4, 2)
assert output_tensor.dtype == torch.float32
assert torch.allclose(output_tensor[..., 0], real_part)
assert torch.allclose(output_tensor[..., 1], imag_part)
assert output_tensor.stride(-1) == 1
print(output_tensor.shape)
print(output_tensor[0, 0, 0].tolist())
