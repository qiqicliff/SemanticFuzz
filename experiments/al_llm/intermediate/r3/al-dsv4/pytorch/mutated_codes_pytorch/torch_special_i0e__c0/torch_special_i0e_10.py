import torch

input_data = torch.tensor([-5.0, -2.0, 0.0, 2.0, 5.0])
result = torch.special.i0e(input_data)
expected = torch.special.i0(input_data) * torch.exp(-torch.abs(input_data))
print("Input:", input_data)
print("Result:", result)
print("Expected:", expected)
print("All close:", torch.allclose(result, expected))
print("Max diff:", (result - expected).abs().max())
print("Shape:", result.shape)
