import torch
import torch.nn.functional as F
input_data = torch.linspace(-3.0, 3.0, steps=13, dtype=torch.float64).reshape(1, 13)
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert output.dtype == input_data.dtype
assert torch.allclose(output, expected)
assert torch.allclose(output, -F.tanhshrink(-input_data))
assert torch.all(output[input_data == 0] == 0)
print(output)
