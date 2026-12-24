import torch
input_tensor = torch.tensor([1, -2, 3, -4])
output_tensor = torch.neg(input_tensor)
print("Input:", input_tensor)
print("Output:", output_tensor)
print("Shape:", output_tensor.shape)
print("Dtype:", output_tensor.dtype)
print("Min:", output_tensor.min())
print("Max:", output_tensor.max())
