import torch
torch.manual_seed(1)
a = torch.randn(2, 5)
b = torch.randn(2, 5)
input_tensor = torch.complex(a, b).to(torch.complex64)
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.dtype == torch.float32
assert output_tensor.shape == (2, 5, 2)
assert output_tensor.is_contiguous()
print(output_tensor)
print(output_tensor.shape)
print(output_tensor.dtype)
print("ok")
