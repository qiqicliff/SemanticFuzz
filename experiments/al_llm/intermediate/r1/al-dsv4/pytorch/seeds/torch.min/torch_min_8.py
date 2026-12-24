import torch
input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0])
result = torch.min(input_tensor, dim=0, keepdim=False)
min_value = result.values
min_index = result.indices
assert len(result) == 2
assert min_value.item() == 1.0
assert min_index.item() == 1
print("min value:", min_value.item())
print("min index:", min_index.item())
print("shape:", tuple(result.values.shape))
print("keepdim:", result.values.shape == torch.Size([]))
print("type:", type(result).__name__)
print("done")
