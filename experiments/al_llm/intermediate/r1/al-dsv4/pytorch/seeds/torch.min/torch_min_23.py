import torch
input_tensor = torch.tensor([[8.0, 3.0, 6.0], [2.0, 9.0, 1.0]])
result = torch.min(input_tensor, dim=1, keepdim=True)
print("Input tensor:")
print(input_tensor)
print("Values shape:", result.values.shape)
print("Indices shape:", result.indices.shape)
for i in range(input_tensor.size(0)):
    print("Row", i, "min:", result.values[i].item(), "at index:", result.indices[i].item())
print("Is named tuple:", isinstance(result, tuple))
print("Fields:", result._fields)
print("Total min:", torch.min(input_tensor).item())
print("Tensor dim:", input_tensor.dim())
print("Done")
