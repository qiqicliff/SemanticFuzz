import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5])
result = torch.special.i0e(input_data)
print("Input:", input_data)
print("Output:", result)
print("Dtype:", result.dtype)
print("Shape:", result.shape)
print("Device:", result.device)
assert result.shape == input_data.shape
print("Done")
