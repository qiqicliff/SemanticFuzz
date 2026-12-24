import torch
input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.is_contiguous()
real_part = output_tensor[..., 0]
imag_part = output_tensor[..., 1]
assert torch.allclose(real_part, input_tensor.real)
assert torch.allclose(imag_part, input_tensor.imag)
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
print("view_as_real ok")
