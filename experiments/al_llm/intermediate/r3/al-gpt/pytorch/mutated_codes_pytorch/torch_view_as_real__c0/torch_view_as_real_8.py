import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (3, 4, 2)
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
assert output_tensor.dtype == torch.float32
output_tensor[..., 0] = 7
assert torch.equal(input_tensor.real, torch.full((3, 4), 7.0))
print(output_tensor.shape)
print(output_tensor.dtype)
print("view reflects real component updates")
