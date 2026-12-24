import torch
input_tensor = torch.randn(2, 3, dtype=torch.complex64)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.dtype == torch.float32
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
input_tensor[0, 0] = torch.complex(1.0, -2.0)
assert output_tensor[0, 0, 0] == 1.0
assert output_tensor[0, 0, 1] == -2.0
print(output_tensor.shape)
print(output_tensor.dtype)
print("view shares storage")
