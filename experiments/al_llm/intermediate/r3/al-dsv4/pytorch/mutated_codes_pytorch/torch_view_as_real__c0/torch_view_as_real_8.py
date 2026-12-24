import torch
torch.manual_seed(0)
input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
print(output_tensor.shape)
print(output_tensor.dtype)
print(output_tensor.is_contiguous())
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
assert output_tensor.stride() == input_tensor.stride() + (1,)
print("ok")
