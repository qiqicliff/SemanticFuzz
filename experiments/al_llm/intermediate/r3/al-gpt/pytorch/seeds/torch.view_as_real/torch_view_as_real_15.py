import torch

input_tensor = torch.tensor([1 + 2j, -3 + 0.5j], dtype=torch.complex64)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 2)
assert torch.allclose(output_tensor[0], torch.tensor([1.0, 2.0]))
assert torch.allclose(output_tensor[1], torch.tensor([-3.0, 0.5]))
output_tensor[1, 1] = 9.0
assert input_tensor[1].imag == 9.0
print(input_tensor)
print(output_tensor)
print(output_tensor.dtype)
