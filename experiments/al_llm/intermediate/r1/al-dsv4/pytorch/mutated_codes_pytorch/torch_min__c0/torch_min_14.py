import torch
input_tensor = torch.tensor([5.0, -2.0, 3.0, 1.0])
result = torch.min(input_tensor, dim=0, keepdim=False)
values = result.values
indices = result.indices
print("input:", input_tensor)
print("min value:", values.item())
print("min index:", indices.item())
print("values:", values)
print("values shape:", values.shape)
print("indices shape:", indices.shape)
assert values.shape == ()
assert indices.shape == ()
print("program3 done")
