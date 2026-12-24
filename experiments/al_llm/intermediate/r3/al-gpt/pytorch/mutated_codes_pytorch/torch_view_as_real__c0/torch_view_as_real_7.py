import torch

real_part = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
imag_part = torch.tensor([[0.5, -0.5], [1.5, -1.5]])
input_tensor = torch.complex(real_part, imag_part)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 2, 2)
assert torch.equal(output_tensor[..., 0], real_part)
assert torch.equal(output_tensor[..., 1], imag_part)
assert output_tensor.untyped_storage().data_ptr() == input_tensor.untyped_storage().data_ptr()
print(output_tensor)
print(output_tensor[1, 0].tolist())
