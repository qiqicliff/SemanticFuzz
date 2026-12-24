import torch

x = torch.tensor([[1.0, 5.0, 2.0], [8.0, 3.0, 0.0]])

result = torch.min(x, dim=1, keepdim=True)

values = result.values
indices = result.indices

print(values)
print(indices)
print(values.shape)
print(indices.shape)
