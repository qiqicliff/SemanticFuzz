import torch
real = torch.randn(4, 5, dtype=torch.float64)
imag = torch.randn(4, 5, dtype=torch.float64)
input_tensor = torch.complex(real, imag)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.dtype == torch.float64
assert output_tensor.shape == (4, 5, 2)
assert output_tensor.size(-1) == 2
assert torch.equal(output_tensor[..., 0], real)
assert torch.equal(output_tensor[..., 1], imag)
print("dtype:", output_tensor.dtype)
print("shape:", output_tensor.shape)
print("test4 passed")
