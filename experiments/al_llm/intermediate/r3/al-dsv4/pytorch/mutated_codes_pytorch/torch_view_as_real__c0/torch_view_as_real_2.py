import torch
real_part = torch.randn(2, 5, dtype=torch.float32)
imag_part = torch.randn(2, 5, dtype=torch.float32)
input_tensor = torch.complex(real_part, imag_part)
assert input_tensor.dtype == torch.complex64
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.dtype == torch.float32
assert output_tensor.shape == (2, 5, 2)
flat = output_tensor.reshape(-1, 2)
for idx in range(flat.size(0)):
    assert flat[idx, 0] == input_tensor.flatten()[idx].real
    assert flat[idx, 1] == input_tensor.flatten()[idx].imag
print("Complex64 view verified")
