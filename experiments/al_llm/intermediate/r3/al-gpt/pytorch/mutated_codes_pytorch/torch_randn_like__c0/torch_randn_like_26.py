import torch
base = torch.randn(8, 10, dtype=torch.float32)
input_tensor = base[:, ::2]
result = torch.randn_like(input_tensor, dtype=torch.float64, device=torch.device("cpu"))
print(input_tensor.shape)
print(input_tensor.stride())
print(result.shape)
print(result.stride())
print(result.dtype)
print(result.layout)
print(result.device)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float64
assert result.device.type == "cpu"
