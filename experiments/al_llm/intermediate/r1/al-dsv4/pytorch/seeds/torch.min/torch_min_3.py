import torch
input_tensor = torch.tensor([[[1.0, 5.0], [3.0, 2.0]], [[4.0, 0.5], [6.0, 7.0]]])
result = torch.min(input_tensor, dim=2, keepdim=True)
print("values shape:", result.values.shape)
print("indices shape:", result.indices.shape)
assert result.values.shape == (2, 2, 1)
assert result.indices.shape == (2, 2, 1)
assert result.values[0, 0, 0].item() == 1.0
assert result.indices[0, 0, 0].item() == 0
assert result.values[1, 0, 0].item() == 0.5
assert result.indices[1, 0, 0].item() == 1
print("min values:")
print(result.values)
print("ok")
