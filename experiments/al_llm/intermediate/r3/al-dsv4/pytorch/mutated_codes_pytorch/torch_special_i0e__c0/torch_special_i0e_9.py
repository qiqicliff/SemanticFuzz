import torch

input_data = torch.tensor([[0.5, 1.5], [2.0, 3.0]])
output = torch.empty_like(input_data)
torch.special.i0e(input_data, out=output)
print("Input:", input_data)
print("Output:", output)
print("Equal:", torch.equal(output, torch.special.i0e(input_data)))
print("Shape:", output.shape)
print("Dtype:", output.dtype)
print("Done")
