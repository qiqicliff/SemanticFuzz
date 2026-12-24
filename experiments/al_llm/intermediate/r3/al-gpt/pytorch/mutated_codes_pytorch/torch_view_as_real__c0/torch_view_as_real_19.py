import torch

real_part = torch.linspace(-1, 1, 6).reshape(2, 3)
imag_part = torch.linspace(1, -1, 6).reshape(2, 3)
input_tensor = torch.complex(real_part, imag_part)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor[..., 0].dtype == torch.float32
assert torch.allclose(output_tensor[..., 0], real_part)
assert torch.allclose(output_tensor[..., 1], imag_part)
assert output_tensor.data_ptr() == input_tensor.data_ptr()
assert torch.view_as_complex(output_tensor).equal(input_tensor)
print(output_tensor[1, 2].tolist())
