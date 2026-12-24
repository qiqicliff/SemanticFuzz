import torch
input_tensor = torch.tensor([[1.0, 8.0], [4.0, 3.0], [2.0, 5.0]])
result = torch.min(input_tensor, dim=0, keepdim=True)
min_values = result.values
min_indices = result.indices
print("input:", input_tensor)
print("dim=0 keepdim=True")
print("min_values:", min_values)
print("min_indices:", min_indices)
print("values shape:", min_values.shape)
print("indices shape:", min_indices.shape)
assert min_values.shape == (1, 2)
assert min_indices.shape == (1, 2)
print("program2 done")
