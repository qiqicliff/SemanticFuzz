import torch
input_tensor = torch.complex(torch.randn(2, 3, 4), torch.randn(2, 3, 4))
input_tensor = input_tensor.to(torch.complex128)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 4, 2)
assert output_tensor.dtype == torch.float64
assert output_tensor.size(-1) == 2
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
assert output_tensor.is_contiguous()
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
print("test4 passed")
