import torch
input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.view_as_real(input_tensor)
print("input shape:", input_tensor.shape)
print("output shape:", output_tensor.shape)
print("output dtype:", output_tensor.dtype)
assert output_tensor.shape == (3, 4, 2)
assert output_tensor.dtype == torch.float32
assert output_tensor.size(-1) == 2
assert output_tensor.is_contiguous()
assert torch.equal(output_tensor[..., 0], input_tensor.real)
assert torch.equal(output_tensor[..., 1], input_tensor.imag)
print("test1 passed")
