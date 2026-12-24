import torch
input_tensor = torch.tensor([2.0, 4.0, 1.0, 3.0], requires_grad=True)
result = torch.min(input_tensor, dim=0, keepdim=True)
min_value = result.values
min_index = result.indices
print("input:", input_tensor)
print("min_value:", min_value)
print("min_index:", min_index)
min_value.sum().backward()
print("gradient:", input_tensor.grad)
print("values shape:", min_value.shape)
assert min_value.shape == (1,)
assert min_index.shape == (1,)
print("program4 done")
