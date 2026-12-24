import torch
input_data = torch.tensor([[1.0, 2.0, 3.0],
                           [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor([4.5, 4.5, 4.5])
print(result)
print(result.shape)
assert torch.allclose(result, expected)
assert result.shape == (3,)
mean_values = torch.mean(input_data, dim=0)
print(mean_values)
assert torch.allclose(mean_values, torch.tensor([2.5, 3.5, 4.5]))
flattened = input_data.flatten()
overall = torch.var(flattened, correction=1)
print(overall)
assert torch.isclose(overall, torch.tensor(3.5))
assert input_data.dtype == torch.float32
print("program 1 passed")
