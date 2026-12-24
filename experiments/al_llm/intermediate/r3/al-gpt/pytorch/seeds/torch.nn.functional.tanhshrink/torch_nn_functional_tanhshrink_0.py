import torch
import torch.nn.functional as F

input_data = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert torch.allclose(output, expected)
assert output.shape == input_data.shape
assert output[2].item() == 0.0
assert torch.isfinite(output).all()
print(output)
