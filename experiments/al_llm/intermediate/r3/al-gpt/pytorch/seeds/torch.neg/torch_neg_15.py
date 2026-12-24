import torch

input_tensor = torch.tensor([1.25, -0.5, 8.0], dtype=torch.float64)
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([-1.25, 0.5, -8.0], dtype=torch.float64)
assert torch.allclose(output_tensor, expected)

print(output_tensor)
