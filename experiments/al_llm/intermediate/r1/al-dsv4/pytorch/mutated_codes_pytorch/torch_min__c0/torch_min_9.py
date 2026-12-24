import torch
input_tensor = torch.tensor([[4.0, 2.0], [3.0, 5.0]])
result = torch.min(input_tensor, dim=1, keepdim=True)
min_values = result.values
min_indices = result.indices
assert min_values.shape == (2, 1)
assert min_indices.shape == (2, 1)
assert min_values[0, 0].item() == 2.0
assert min_values[1, 0].item() == 3.0
assert min_indices[0, 0].item() == 1
assert min_indices[1, 0].item() == 0
print(min_values)
print(min_indices)
print("done")
