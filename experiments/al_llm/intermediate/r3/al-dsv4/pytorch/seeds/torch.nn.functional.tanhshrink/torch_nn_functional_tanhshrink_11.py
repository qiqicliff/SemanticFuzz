import torch
import torch.nn.functional as F

torch.manual_seed(0)
input_data = torch.randn(4, 5, dtype=torch.float32)
output = F.tanhshrink(input_data)
print(output)
assert output.shape == (4, 5)
expected = input_data - torch.tanh(input_data)
assert torch.allclose(output, expected)
print("random ok")
