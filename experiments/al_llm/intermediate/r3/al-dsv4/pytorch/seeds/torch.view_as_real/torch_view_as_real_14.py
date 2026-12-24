import torch
input_tensor = torch.zeros(2, 3, dtype=torch.complex64)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 3, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.is_contiguous()
assert torch.all(output_tensor[..., 0] == 0)
assert torch.all(output_tensor[..., 1] == 0)
input_tensor[0, 0] = 3.5 + 4.5j
assert output_tensor[0, 0, 0] == 3.5
assert output_tensor[0, 0, 1] == 4.5
print("zero and mutation test:", output_tensor[0, 0])
print("test3 passed")
