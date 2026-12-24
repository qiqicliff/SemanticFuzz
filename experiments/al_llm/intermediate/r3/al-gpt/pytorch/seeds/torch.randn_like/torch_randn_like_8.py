import torch
input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(
    input_tensor,
    dtype=torch.float64,
    layout=torch.strided,
    device="cpu",
    requires_grad=False,
    memory_format=torch.preserve_format,
)
print(result.shape)
print(result.dtype, result.device, result.layout)
print(result.requires_grad)
