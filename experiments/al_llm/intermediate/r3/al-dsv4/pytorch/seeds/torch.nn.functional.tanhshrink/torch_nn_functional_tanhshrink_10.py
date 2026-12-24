import torch
import torch.nn.functional as F

input_data = torch.tensor([[[0.0, 1.0], [2.0, 3.0]], [[-1.0, -2.0], [-3.0, -4.0]]], dtype=torch.float64)
output = F.tanhshrink(input_data)
print(output.dtype)
print(output)

assert output.dtype == torch.float64
assert torch.allclose(output, input_data - torch.tanh(input_data))
print("float64 ok")
