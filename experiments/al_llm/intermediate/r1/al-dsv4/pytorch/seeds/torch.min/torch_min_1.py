import torch
x = torch.tensor([[3.0, 1.0, 4.0], [2.0, 0.5, 6.0]])
result = torch.min(x, dim=1, keepdim=True)
print("values shape:", result.values.shape)
print("indices shape:", result.indices.shape)
assert result.values.shape == (2, 1)
assert result.indices.shape == (2, 1)
assert result.values[0, 0].item() == 1.0
assert result.indices[0, 0].item() == 1
assert result.values[1, 0].item() == 0.5
assert result.indices[1, 0].item() == 1
print("min values:")
print(result.values)
print("ok")
