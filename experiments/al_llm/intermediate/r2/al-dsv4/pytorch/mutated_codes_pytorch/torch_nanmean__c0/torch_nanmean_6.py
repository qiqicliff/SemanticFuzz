import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
result = torch.nanmean(input_data, dtype=torch.float64)

print("Input tensor:")
print(input_data)
print("Number of non-NaN elements:")
print(torch.isfinite(input_data).sum())
print("Global nanmean:")
print(result)

expected_value = (1.0 + 3.0 + 4.0 + 5.0) / 4
expected = torch.tensor(expected_value, dtype=torch.float64)
print("Expected:")
print(expected)

assert torch.allclose(result, expected)
assert result.dim() == 0
assert result.dtype == torch.float64

print("nanmean global dtype test passed")
