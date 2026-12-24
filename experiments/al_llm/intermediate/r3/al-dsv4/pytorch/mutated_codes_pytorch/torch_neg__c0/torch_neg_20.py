import torch
input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
print("Input:", input_tensor)
print("Output:", output_tensor)
print("Shape:", output_tensor.shape)
print("Dtype:", output_tensor.dtype)
print("Negated manually:", -input_tensor)
print("Equal:", torch.equal(output_tensor, -input_tensor))
