import torch
import torch.nn.functional as F

input_data = torch.tensor([[100.0, -100.0, 3.5], [0.1, -0.1, 1e-6]], dtype=torch.float64)
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
print(output)
print(torch.allclose(output, expected))
