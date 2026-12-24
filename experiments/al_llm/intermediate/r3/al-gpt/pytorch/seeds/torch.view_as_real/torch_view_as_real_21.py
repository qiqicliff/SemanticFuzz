import torch

real = torch.arange(6, dtype=torch.float32).reshape(2, 3)
imag = torch.full((2, 3), -2.0)
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.stride()[-1] == 1
assert torch.all(output_tensor[..., 0] == real)
assert torch.all(output_tensor[..., 1] == imag)
assert output_tensor.is_contiguous()
print(output_tensor)
