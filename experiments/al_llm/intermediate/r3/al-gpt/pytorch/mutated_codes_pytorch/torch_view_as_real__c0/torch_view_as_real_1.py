import torch

input_tensor = torch.tensor([1 + 2j, -3 + 4j, 0 - 1j], dtype=torch.complex64)
output_tensor = torch.view_as_real(input_tensor)
expected = torch.tensor([[1, 2], [-3, 4], [0, -1]], dtype=torch.float32)
assert output_tensor.shape == (3, 2)
assert output_tensor.dtype == torch.float32
assert torch.allclose(output_tensor, expected)
assert torch.equal(torch.view_as_real(input_tensor), output_tensor)
assert output_tensor.is_contiguous()
output_tensor[1, 1] = 8
assert input_tensor[1].imag == 8
print(output_tensor)
