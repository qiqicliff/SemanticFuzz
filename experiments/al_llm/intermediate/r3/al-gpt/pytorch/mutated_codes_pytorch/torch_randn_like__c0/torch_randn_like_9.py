import torch
base = torch.randn(2, 3, 4, dtype=torch.float64)
input_tensor = base.transpose(0, 2)
result = torch.randn_like(
    input_tensor,
    dtype=torch.float32,
    device=input_tensor.device,
    layout=input_tensor.layout,
    memory_format=torch.contiguous_format,
    requires_grad=True,
)
print(input_tensor.shape, input_tensor.stride())
print(result.shape, result.stride())
print(result.dtype, result.requires_grad)
