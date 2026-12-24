import torch

input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0])
result = torch.min(input_tensor, dim=0, keepdim=False)
print("values:", result.values)
print("indices:", result.indices)
assert result.values.item() == 1.0
assert result.indices.item() == 1
assert result.values.dim() == 0
assert result.indices.dim() == 0
assert result.values.shape == torch.Size([])
assert result.indices.shape == torch.Size([])
print("min value:", result.values.item())
print("min index:", result.indices.item())
