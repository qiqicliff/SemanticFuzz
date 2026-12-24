import torch

input_tensor = torch.complex(torch.randn(2, 0, 3), torch.randn(2, 0, 3))
output_tensor = torch.view_as_real(input_tensor)
assert output_tensor.shape == (2, 0, 3, 2)
assert output_tensor.numel() == 0
assert output_tensor.dtype == torch.float32
assert output_tensor.is_complex() is False
assert output_tensor.shape[-1] == 2
print("empty complex input shape:", tuple(input_tensor.shape))
print("real view shape:", tuple(output_tensor.shape))
print("empty input is supported")
