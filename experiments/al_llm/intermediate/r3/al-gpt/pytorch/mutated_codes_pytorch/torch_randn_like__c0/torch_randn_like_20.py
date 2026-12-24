import torch
torch.manual_seed(2)
input_tensor = torch.randn((4, 2), dtype=torch.float16, device="cpu")
result = torch.randn_like(input_tensor, dtype=torch.float64, layout=torch.strided, device="cpu")
assert result.shape == input_tensor.shape
assert result.dtype == torch.float64
assert result.layout == input_tensor.layout
assert result.device.type == "cpu"
assert result.requires_grad is False
print(result)
