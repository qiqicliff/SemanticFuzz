import torch
input_tensor = torch.randn(9223372036854775807, 4, 5, dtype=torch.float32,
    device='cpu', requires_grad=True)
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.
    strided, device='cpu', requires_grad=False)
assert result.shape == input_tensor.shape
assert result.dtype == input_tensor.dtype
assert result.device == input_tensor.device
assert result.layout == input_tensor.layout
assert not result.requires_grad
assert result.requires_grad != input_tensor.requires_grad
