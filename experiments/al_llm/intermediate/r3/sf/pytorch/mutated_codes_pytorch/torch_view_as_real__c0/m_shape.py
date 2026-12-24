import torch

input_tensor = torch.complex(torch.randn(1024, 1024), torch.randn(1024, 1024))
output_tensor = torch.view_as_real(input_tensor)

assert output_tensor.shape == (1024, 1024, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.requires_grad == input_tensor.requires_grad
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
