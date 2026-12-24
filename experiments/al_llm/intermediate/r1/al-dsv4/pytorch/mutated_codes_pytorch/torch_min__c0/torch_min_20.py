import torch
input_tensor = torch.tensor([[3.0, 1.0, 4.0], [2.0, 8.0, 0.0]])
result = torch.min(input_tensor, dim=0, keepdim=False)
min_values = result.values
min_indices = result.indices
print("Input tensor:")
print(input_tensor)
print("Min values along dim 0:")
print(min_values)
print("Indices:")
print(min_indices)
print("Keepdim:", result.values.shape)
print("Number of dims:", input_tensor.dim())
print("Done")
