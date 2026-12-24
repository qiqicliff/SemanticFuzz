import torch
input_tensor = torch.tensor(5)
output_tensor = torch.neg(input_tensor)
assert output_tensor.item() == -5
print("input:", input_tensor.item())
print("output:", output_tensor.item())
print("shape:", output_tensor.shape)
print("dtype:", output_tensor.dtype)
print("neg scalar done")
