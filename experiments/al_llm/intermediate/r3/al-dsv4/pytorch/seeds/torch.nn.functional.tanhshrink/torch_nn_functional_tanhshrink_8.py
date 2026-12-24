import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
output = F.tanhshrink(input_data)
print(output)

assert output.shape == input_data.shape
assert torch.allclose(output, input_data - torch.tanh(input_data))

print("ok")
