import torch
input_tensor = torch.tensor([[5.0, 2.0], [3.0, 9.0], [7.0, 1.0]])
result = torch.min(input_tensor, dim=1, keepdim=True)
values = result.values
indices = result.indices
print("Shape with keepdim:", values.shape)
print("Values:", values)
print("Indices:", indices)
print("Squeezed values:", values.squeeze())
print("Squeezed indices:", indices.squeeze())
print("Flattened min:", torch.min(input_tensor))
print("Global min:", torch.min(input_tensor).item())
print("Number of elements:", input_tensor.numel())
print("Done")
