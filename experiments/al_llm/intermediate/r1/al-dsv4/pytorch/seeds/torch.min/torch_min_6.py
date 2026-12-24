import torch

input_tensor = torch.tensor([[[1.0, 5.0], [3.0, 2.0]], [[0.0, 4.0], [2.0, 6.0]]])
result = torch.min(input_tensor, dim=1, keepdim=False)
values, indices = result
print("values shape:", values.shape)
print("indices shape:", indices.shape)
print(values)
print(indices)
assert values.shape == (2, 2)
assert indices.shape == (2, 2)
assert torch.equal(values, torch.tensor([[1.0, 2.0], [0.0, 4.0]]))
assert torch.equal(indices, torch.tensor([[0, 1], [0, 1]]))
print("3D min done")
