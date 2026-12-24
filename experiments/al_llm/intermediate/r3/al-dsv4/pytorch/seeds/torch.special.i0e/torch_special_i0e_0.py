import torch
input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
print("Input:", input_data)
print("Output:", result)
print("Shape:", result.shape)
print("Dtype:", result.dtype)
print("Max:", result.max())
print("Min:", result.min())
assert result.shape == input_data.shape
print("Done")
