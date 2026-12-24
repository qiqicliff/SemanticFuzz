import torch
input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
print(result.shape)
print(result.dtype)
print(result.device)
print(result.requires_grad)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert result.device == torch.device("cpu")
assert not result.requires_grad
print("ok")
