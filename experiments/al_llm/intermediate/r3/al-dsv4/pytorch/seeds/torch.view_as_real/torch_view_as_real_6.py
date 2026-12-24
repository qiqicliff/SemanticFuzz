import torch
real = torch.randn(4, 6, 2)
complex_tensor = torch.view_as_complex(real)
output_tensor = torch.view_as_real(complex_tensor)
assert output_tensor.shape == real.shape
assert output_tensor.dtype == real.dtype
assert torch.equal(output_tensor, real)
assert output_tensor.data_ptr() == real.data_ptr()
assert output_tensor.stride() == real.stride()
assert output_tensor.shape[-1] == 2
print("roundtrip shape:", output_tensor.shape)
print("roundtrip dtype:", output_tensor.dtype)
print("test3 passed")
