import torch

input_tensor = torch.empty((2, 0, 5), dtype=torch.complex128)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 0, 5, 2)
assert output_tensor.dtype == torch.float64
assert output_tensor.numel() == 0
assert output_tensor.size(-1) == 2
sample = torch.complex(torch.tensor([[1.5, -2.0]]), torch.tensor([[3.0, 4.5]]))
sample_view = torch.view_as_real(sample)
assert sample_view.shape == (1, 2, 2)
assert torch.allclose(sample_view[0, 1], torch.tensor([-2.0, 4.5]))
print(output_tensor.shape, sample_view)
