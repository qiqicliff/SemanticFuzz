import torch

input_tensor = torch.complex(torch.arange(6).reshape(2, 3).float(), torch.ones(2, 3))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.dtype == torch.float32
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
print(input_tensor)
print(output_tensor)
print(output_tensor.stride())
print(output_tensor.is_contiguous())
