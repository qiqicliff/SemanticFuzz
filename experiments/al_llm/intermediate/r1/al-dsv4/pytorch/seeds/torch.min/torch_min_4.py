import torch

input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0])
result = torch.min(input_tensor, dim=0, keepdim=False)
values, indices = result
print("values:", values)
print("indices:", indices)
print("result type:", type(result))
assert torch.equal(values, torch.tensor(1.0))
assert indices.item() == 1
print("min value:", values.item())
print("min index:", indices.item())

print("done")
