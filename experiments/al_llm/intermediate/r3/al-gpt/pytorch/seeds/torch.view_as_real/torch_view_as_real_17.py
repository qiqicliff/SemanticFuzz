import torch

real_part = torch.arange(12, dtype=torch.float32).reshape(3, 4)
imag_part = torch.arange(12, 24, dtype=torch.float32).reshape(3, 4)
input_tensor = torch.complex(real_part, imag_part)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert torch.equal(output_tensor[..., 0], real_part)
assert torch.equal(output_tensor[..., 1], imag_part)
assert output_tensor.is_contiguous()
assert torch.view_as_complex(output_tensor).equal(input_tensor)
print(output_tensor[0, 0].tolist())
