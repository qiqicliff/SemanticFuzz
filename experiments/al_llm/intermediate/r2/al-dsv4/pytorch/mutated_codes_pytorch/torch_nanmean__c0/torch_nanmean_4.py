import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dim=1, keepdim=False, dtype=torch.float32)

print("Input tensor:")
print(input_data)
print("Result shape:")
print(result.shape)
print("Mean values:")
print(result)

expected = torch.tensor([2.0, 4.5])
print("Expected values:")
print(expected)

assert torch.allclose(result, expected)
assert result.shape == (2,)
assert result.dtype == torch.float32

print("nanmean dim=1 test passed")
