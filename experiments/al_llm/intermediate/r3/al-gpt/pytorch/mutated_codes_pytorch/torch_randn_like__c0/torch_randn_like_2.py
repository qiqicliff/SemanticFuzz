import torch

input_tensor = torch.empty((4, 2), dtype=torch.float32)
result = torch.randn_like(
    input_tensor,
    layout=torch.strided,
    device=torch.device("cpu"),
    memory_format=torch.contiguous_format
)
print(result.shape)
print(result.dtype)
print(result.layout)
print(result.is_contiguous())
print(result.device)
print(result.requires_grad)
