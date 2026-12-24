import torch
scalar_tensor = torch.tensor(-5.0)
output_tensor = torch.neg(scalar_tensor)
expected_tensor = torch.tensor(5.0)
assert output_tensor.shape == expected_tensor.shape
assert torch.equal(output_tensor, expected_tensor)
print("scalar input:", scalar_tensor)
print("scalar output:", output_tensor)
print("test passed")
