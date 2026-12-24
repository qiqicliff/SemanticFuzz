import torch
input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.shape[-1] == 2
manual = torch.stack((input_tensor.real, input_tensor.imag), dim=-1)
assert torch.equal(output_tensor, manual)
assert output_tensor.is_contiguous()
assert output_tensor.data_ptr() == input_tensor.data_ptr()
print("test1 passed")
