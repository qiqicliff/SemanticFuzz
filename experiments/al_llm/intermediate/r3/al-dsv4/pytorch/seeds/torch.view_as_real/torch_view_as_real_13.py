import torch
real = torch.arange(1, 7, dtype=torch.float32).reshape(2, 3)
imag = torch.arange(7, 13, dtype=torch.float32).reshape(2, 3)
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.shape == input_tensor.shape + (2,)
assert torch.equal(output_tensor[..., 0], real)
assert torch.equal(output_tensor[..., 1], imag)
print("real part:", output_tensor[..., 0])
print("imag part:", output_tensor[..., 1])
print("test2 passed")
