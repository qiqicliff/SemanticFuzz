import torch
torch.manual_seed(0)
input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
expected_shape = (3, 4, 2)
assert output_tensor.shape == expected_shape
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
print("real part:", output_tensor[..., 0])
print("imag part:", output_tensor[..., 1])
print("view_as_real succeeded")
