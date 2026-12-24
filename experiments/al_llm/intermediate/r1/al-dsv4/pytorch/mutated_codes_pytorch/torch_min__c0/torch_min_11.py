import torch
input_tensor = torch.tensor([5.0, 3.0, 2.0, 8.0])
result = torch.min(input_tensor, dim=0, keepdim=True)
min_value = result.values
min_index = result.indices
assert min_value.shape == (1,)
assert min_index.shape == (1,)
assert min_value[0].item() == 2.0
assert min_index[0].item() == 2
print("min_value:", min_value)
print("min_index:", min_index)
print("min_value shape:", tuple(min_value.shape))
print("min_index shape:", tuple(min_index.shape))
print("done")
