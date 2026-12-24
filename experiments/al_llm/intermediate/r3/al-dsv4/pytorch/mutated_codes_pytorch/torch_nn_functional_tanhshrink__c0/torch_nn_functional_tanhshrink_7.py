import torch
import torch.nn.functional as F

input_data = torch.linspace(-3.0, 3.0, 7)
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert torch.equal(output, expected)
print("input:", input_data.tolist())
print("output:", output.tolist())
print("all elements checked")
print("numel:", output.numel())
