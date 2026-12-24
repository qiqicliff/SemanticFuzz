import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)
output = F.tanhshrink(input_data)
expected = input_data - torch.tanh(input_data)
assert torch.allclose(output, expected)
print("shape:", output.shape)
print("dtype:", output.dtype)
print("finite:", torch.isfinite(output).all().item())
print(output)
