import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
print("Input:", input_data)
print("Result:", result)
print("Shape:", result.shape)
print("Dtype:", result.dtype)
expected = torch.exp(-torch.abs(input_data)) * torch.special.i0(input_data)
print("Expected:", expected)
comparison = torch.allclose(result, expected)
print("All close:", comparison)
assert comparison
