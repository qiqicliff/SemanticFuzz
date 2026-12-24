import torch

input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0])

result = torch.min(input_tensor, dim=0, keepdim=False)

values = result.values
indices = result.indices

print(result)
print(values)
print(indices)
print(values.item())
print(indices.item())
