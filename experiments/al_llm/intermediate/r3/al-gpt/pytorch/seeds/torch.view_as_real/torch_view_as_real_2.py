import torch

real = torch.arange(12, dtype=torch.float32).reshape(3, 4)
imag = torch.full((3, 4), -2.0)
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.stride() == (8, 2, 1)
assert torch.equal(output_tensor[..., 0], real)
assert torch.equal(output_tensor[..., 1], imag)
assert output_tensor.storage_offset() == input_tensor.storage_offset()
assert torch.all(output_tensor[..., 1] == -2)
print(output_tensor.shape, output_tensor.stride())
