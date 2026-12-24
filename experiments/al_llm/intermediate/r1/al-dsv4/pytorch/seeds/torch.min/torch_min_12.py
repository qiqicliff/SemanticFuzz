import torch
input_tensor = torch.tensor([[3.0, 1.0, 4.0], [2.0, 5.0, 0.0]])
result = torch.min(input_tensor, dim=1, keepdim=False)
values = result.values
indices = result.indices
print("input:", input_tensor)
print("shape:", input_tensor.shape)
print("min_values:", values)
print("min_indices:", indices)
print("values shape:", values.shape)
print("indices shape:", indices.shape)
assert values.shape == (2,)
assert indices.shape == (2,)
print("program1 done")
