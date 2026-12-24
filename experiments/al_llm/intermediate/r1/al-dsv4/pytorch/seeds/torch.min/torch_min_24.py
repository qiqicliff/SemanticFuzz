import torch

input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0])
result = torch.min(input_tensor, dim=0, keepdim=False)

print("Input tensor:", input_tensor)
print("Minimum value:", result.values)
print("Minimum index:", result.indices)

expected_value = torch.tensor(1.0)
expected_index = torch.tensor(1)
assert torch.equal(result.values, expected_value)
assert torch.equal(result.indices, expected_index)
print("Test passed")
