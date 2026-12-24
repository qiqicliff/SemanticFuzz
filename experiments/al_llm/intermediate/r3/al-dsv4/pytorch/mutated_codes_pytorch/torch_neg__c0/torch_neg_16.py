import torch
input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])
output_tensor = torch.neg(input_tensor)
expected_tensor = torch.tensor([-1.0, 2.0, -3.5, 4.2])
assert output_tensor.shape == expected_tensor.shape
assert torch.allclose(output_tensor, expected_tensor)
print("input:", input_tensor)
print("output:", output_tensor)
print("test passed")
