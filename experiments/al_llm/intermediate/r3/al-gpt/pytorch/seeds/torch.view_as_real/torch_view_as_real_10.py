import torch

input_tensor = torch.complex(torch.randn(2, 3, 4), torch.randn(2, 3, 4))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 4, 2)
assert output_tensor.stride()[-1] == 1
assert torch.allclose(output_tensor[..., 0], input_tensor.real)
assert torch.allclose(output_tensor[..., 1], input_tensor.imag)
input_tensor[1, 2, 3] = torch.tensor(5 + 6j)
assert output_tensor[1, 2, 3, 0].item() == 5
assert output_tensor[1, 2, 3, 1].item() == 6
print("shape:", output_tensor.shape)
print("view tracks input mutations")
