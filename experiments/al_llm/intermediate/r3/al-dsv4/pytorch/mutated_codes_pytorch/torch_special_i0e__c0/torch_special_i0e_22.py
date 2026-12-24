import torch
input_data = torch.linspace(-5.0, 5.0, steps=11)
result = torch.special.i0e(input_data)
print("Input:", input_data)
print("Result:", result)
print("Min:", result.min())
print("Max:", result.max())
print("Sum:", result.sum())
positive_part = input_data[input_data > 0]
print("Positive inputs:", positive_part)
print("Corresponding results:", result[input_data > 0])
